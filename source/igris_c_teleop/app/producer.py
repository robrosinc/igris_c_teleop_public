"""vr_system headset teleoperation producer: VRS1 -> GMR -> ROS 2 frame + igris_c_sdk DDS.

Pipeline::

    headset (vr_system pawn, VRS1 FlatBuffers over TCP, this host :9102)
      -> vr_link.TcpVRDevice (gmr joint convention adapter)
      -> SourceTimeline (--no_source_timing)                        the steps down to the ROS frame run once per new
                                                                    headset record, timed on the headset clock; the DDS
                                                                    outputs below keep the loop rate (--target_fps)
      -> GeneralMotionRetargeting(xrobot -> robros_igris_c_v2)      body IK, 38 qpos
      -> NeckOverride                                               HMD-relative neck into qpos
      -> ArmHold                                                    arm joints frozen while the bare hand is untracked
      -> ConvergeGate (LowState + robotstate + VRS1 teleop_state)   ramp from the robot's measured pose on Start /
                                                                    Resume / low-level entry; arms and neck by
                                                                    default, waist and legs live (--converge_joints)
      -> RetargetFramePayloadBuilder                                the motion reference; --target picks one transport
                                                                    (app/targets.py):
           -> RetargetFrameRosPublisher (every target but isaac)    /gmr/teleop/retarget_frame (String, domain 91)
                                                                    -> igris_c_inference_node (ONNX WBC -> DDS lowcmd)
           -> RetargetFrameDdsPublisher (--target isaac)            <ns>/teleop/retarget_frame (DDS Joy_: frame + active
                                                                    state) -> hit-igris-c-integration sim_robot
      -> HandTargets -> HandCmdDdsPublisher                         <ns>/handcmd (DDS HandCmd, fingers bypass the policy)
      -> ThumbstickWalk -> CmdVelDdsPublisher (--no_walk_dds)       <ns>/cmd_vel (DDS TwistStamped: left stick -> vx/vy,
                                                                    right stick -> yaw rate, the robot's gamepad layout and
                                                                    numbers; the robot's walk mode consumes it, the
                                                                    low-level policy ignores it)
      -> ControllerEvents -> ControlModeClient                      <ns>/service/control_mode/request (DDS service)
      -> RefStateDdsPublisher (opt-in, --ref_dds_topic)             <ns>/gmr/refstate (DDS MasterArmState: the 31
                                                                    retargeted joints, headset hand-overlay display only)
      -> ControllerStatePublisher (vr_link, --no_controller_dds)    <ns>/vr/controller (DDS Joy_: headset-UI recording
                                                                    toggle counter, session id, controller axes; read by
                                                                    episode recorders such as the hit-tasks Isaac bridge)
      -> MotionFeedbackPublisher (vr_link, --no_motion_feedback_dds) <ns>/teleop/motion_feedback (DDS Joy_: converging
                                                                    flag, per-arm hold; vr-link-stream puts it into
                                                                    Signals for the headset HUD. The progress axis is
                                                                    deprecated and sent as 0)
      -> ReferenceViewer (--no_viewer)                              MuJoCo window on this PC: the published reference
                                                                    pose + the GMR IK targets, display only (app/viewer.py);
                                                                    skipped on a host without a display

Run order on the robot NUC (one terminal each):
  1. igris_c controller / bridge (DDS lowstate, lowcmd, handcmd, control-mode service) - human-operated.
  2. this producer:  python -m igris_c_teleop --dds_namespace <robot namespace> [--measure_fps]
     then put the headset in Active so the skeleton streams ("VR skeleton connected" in the log).
  3. ros2 run igris_c_inference_public igris_c_inference_node --config <policy>/params.yaml
     The node needs 46 frames within 5 s of start, so step 2 must be streaming first.
     Nothing is published while the skeleton is absent; the inference node holds its last reference.

Controller buttons (rising edge, once per press, while the skeleton is connected):
  right B -> low-level joint control (redundant: the inference node enters it itself),
  right thumbstick click -> joint position hold (stop), left thumbstick click -> preset HOME.
  Right A is consumed by the headset. While the headset is Paused it re-sends a frozen snapshot,
  so buttons are only detectable while Active. ``--no_mode_events`` disables all three.
Thumbsticks (walk velocity, while Active): left forward/back -> vx, left left/right -> vy, right
  left/right -> yaw rate, as on the robot's gamepad (uplink/walk.py). cmd_vel streams at the producer
  rate only while a stick is outside its deadzone; after the last such sample (release, pause, skeleton
  loss, exit) 5 stop samples go out, then nothing, so idle sticks leave the robot's single walk lane to
  the phone app or the gamepad (the robot's controller also zeroes it after 500 ms without a sample).
  ``--walk_stream_idle`` streams zeros for the whole Active time as before.

DDS outputs are ON by default (``--no_dds`` for a ROS-only session, e.g. with ``--replay_vrs1``;
not with ``--target isaac``, whose reference travels on DDS).
They move the robot and change its control mode: ROBROS hardware approval and the verification
plan in README.md apply before running against the robot. The controller relay on
``vr/controller`` is state for recorders only (no robot command); the contract and the
publisher class belong to vr_link (``vr_link.messages.teleop_dds``, ``vr_link.network.dds.teleop``),
this producer merely hosts the publisher and counts headset (re)connections for ``session_id``.
"""

from __future__ import annotations

import argparse
import logging
import math
import signal
import time
import uuid
from pathlib import Path

import numpy as np
from general_motion_retargeting.hand_retarget.igris_c_hand_command import HandSourceArbiter
from vr_link.messages.teleop_dds import CONTROLLER_TOPIC as DEFAULT_CONTROLLER_TOPIC
from vr_link.messages.teleop_dds import MOTION_FEEDBACK_TOPIC as DEFAULT_MOTION_FEEDBACK_TOPIC
from vr_link.messages.teleop_dds import MotionFeedbackSample, controller_sample_from_vr_state
from vr_link.network.dds.teleop import ControllerStatePublisher, MotionFeedbackPublisher
from vr_link.types import TeleopState

from ..dds import (
    DEFAULT_CMD_VEL_TOPIC,
    DEFAULT_HAND_TOPIC,
    DEFAULT_LOWSTATE_TOPIC,
    DEFAULT_REF_TOPIC,
    DEFAULT_RETARGET_TOPIC,
    DEFAULT_ROBOTSTATE_TOPIC,
    TOPIC_NAMINGS,
    CmdVelDdsPublisher,
    ControlModeClient,
    DdsChannel,
    HandCmdDdsPublisher,
    LowStateSubscriber,
    RefStateDdsPublisher,
    RetargetFrameDdsPublisher,
    RobotModeSubscriber,
)
from ..retarget.hands import FINGER_SOURCES, MOTOR_IDS, HandTargets
from ..retarget.neck import NeckOverride, head_relative_neck_angles
from ..retarget.retarget_frame import FREE_JOINT_QPOS_SIZE, RetargetFramePayloadBuilder, to_ros_payload
from ..ros.publisher import DEFAULT_ACTIVE_TOPIC, DEFAULT_NODE_NAME, DEFAULT_ROS_DOMAIN_ID, DEFAULT_ROS_TOPIC, RetargetFrameRosPublisher
from ..shaping.anchor import OperatorFrameAnchor
from ..shaping.arm_hold import SIDES, ArmHold
from ..shaping.converge import (
    CONVERGE_JOINT_SETS,
    ConvergeGate,
    ConvergeStatus,
    converge_qpos_indices,
    low_level_modes_from_sdk,
)
from ..uplink.controller import ConnectionSessions, ControllerEvents
from ..uplink.source_timing import SourceTick, SourceTimeline
from ..uplink.walk import (
    DEFAULT_DEADZONE,
    DEFAULT_MAX_LINEAR,
    DEFAULT_MAX_YAW_RATE,
    WALK_STOP,
    ThumbstickWalk,
    WalkStream,
)
from ..uplink.vrs1_source import DEFAULT_POSE_PORT, Vrs1FileSource, build_human_data, open_live_device, skeleton_complete
from .targets import DEFAULT_TARGET, TARGETS, reference_over_dds
from .viewer import DEFAULT_VIEWER_FPS, ReferenceViewer

logger = logging.getLogger("igris_c_teleop")

DEFAULT_ROBOT = "robros_igris_c_v2"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m igris_c_teleop", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--target",
        choices=TARGETS,
        default=DEFAULT_TARGET,
        help="What this session drives; it selects the motion-reference transport. isaac: CycloneDDS retarget frame "
        "(--retarget_dds_topic), no ROS 2 publisher. Every other target: ROS 2 (--ros_topic), as the robot's "
        "inference node reads it. `pixi run teleop` forwards its own --target.",
    )
    vr = parser.add_argument_group("VRS1 input")
    vr.add_argument("--pose_host", type=str, default="0.0.0.0", help="Interface the VRS1 listener binds to.")
    vr.add_argument("--pose_port", type=int, default=DEFAULT_POSE_PORT, help="TCP port the headset's VRS1 uplink connects to.")
    vr.add_argument("--stale_timeout", type=float, default=0.5, help="Seconds without a VRS1 record before the device counts as disconnected.")
    vr.add_argument("--replay_vrs1", type=Path, default=None, help="Loop a .vrs1 recording instead of listening for the headset.")

    retarget = parser.add_argument_group("retargeting")
    retarget.add_argument("--robot", type=str, default=DEFAULT_ROBOT, help="GMR target robot.")
    retarget.add_argument("--actual_human_height", type=float, default=1.65, help="Operator height passed to GMR (m).")
    retarget.add_argument(
        "--target_fps", type=float, default=100.0,
        help="Loop rate (Hz): the headset is polled and the DDS outputs are written at this rate. The reference "
        "frame is retargeted and published once per new headset record (see --no_source_timing).",
    )
    retarget.add_argument(
        "--no_source_timing", action="store_true",
        help="Timing as before 2026-11-26: retarget and publish the newest record on every loop tick, velocities "
        "from the host clock, no session_id / source_timestamp_ns / source_session_id in record_meta.",
    )
    retarget.add_argument("--velocity_lpf_hz", type=float, default=8.0, help="First-order LPF cutoff for published velocities; 0 disables.")
    retarget.add_argument("--zero_velocity_frames", type=int, default=10, help="Frames after (re)connection that publish zero velocities.")
    retarget.add_argument("--invert_neck_yaw", action="store_true", help="Negate the HMD-derived neck yaw before publishing.")
    retarget.add_argument("--invert_neck_pitch", action="store_true", help="Negate the HMD-derived neck pitch before publishing.")
    retarget.add_argument(
        "--finger_source",
        choices=FINGER_SOURCES,
        default="auto",
        help="auto (default): per hand, hand-tracking finger curl while tracked, controller grip while the headset "
        "reports the controller tracked (in hand) or once controller input appears, hold otherwise; hand/grip: force "
        "one source; none: no hand command.",
    )

    ros = parser.add_argument_group("ROS 2 output (motion reference; every target but isaac)")
    ros.add_argument("--ros_domain_id", type=int, default=DEFAULT_ROS_DOMAIN_ID, help="Must match the inference command.yaml domain_id.")
    ros.add_argument("--ros_topic", type=str, default=DEFAULT_ROS_TOPIC)
    ros.add_argument("--ros_active_topic", type=str, default=DEFAULT_ACTIVE_TOPIC)
    ros.add_argument("--ros_node_name", type=str, default=DEFAULT_NODE_NAME)

    dds = parser.add_argument_group("igris_c_sdk DDS output (hand command, control mode; motion reference on --target isaac)")
    dds.add_argument(
        "--no_dds", action="store_true",
        help="Publish the ROS frame only; no HandCmd, no control-mode requests. Not available with --target isaac.",
    )
    dds.add_argument("--dds_domain_id", type=int, default=0)
    dds.add_argument(
        "--dds_namespace",
        type=str,
        default=None,
        help="Robot-unit namespace (igris_c configs/robot/*.yaml). Required unless --no_dds: a wrong value fails silently.",
    )
    dds.add_argument(
        "--dds_interface",
        type=str,
        default=None,
        help="Pin CycloneDDS to one network interface (e.g. 'lo' for same-PC simulator loopback); unset honours $CYCLONEDDS_URI / defaults.",
    )
    dds.add_argument("--dds_topic_naming", choices=TOPIC_NAMINGS, default="native", help="Must match the robot's igris_c.network.dds_topic_naming.")
    dds.add_argument("--hand_dds_topic", type=str, default=DEFAULT_HAND_TOPIC, help="Bare HandCmd topic (resolved under the namespace).")
    dds.add_argument("--control_mode_timeout_ms", type=int, default=3000, help="Service timeout per control-mode request.")
    dds.add_argument("--no_mode_events", action="store_true", help="Ignore controller buttons (no control-mode requests).")
    dds.add_argument(
        "--retarget_dds_topic",
        type=str,
        default=DEFAULT_RETARGET_TOPIC,
        metavar="TOPIC",
        help=f"--target isaac: bare Joy_ topic carrying the whole-body retarget frame and active state "
        f"(default {DEFAULT_RETARGET_TOPIC}). Unused on every other target.",
    )
    dds.add_argument(
        "--ref_dds_topic",
        type=str,
        default=DEFAULT_REF_TOPIC,
        metavar="TOPIC",
        help=f"Also publish the 31 retargeted joints as MasterArmState on this bare topic (headset hand-overlay display "
        f"input, e.g. {DEFAULT_REF_TOPIC}). Off unless given; the robot bridge does not read it.",
    )
    dds.add_argument(
        "--controller_dds_topic",
        type=str,
        default=DEFAULT_CONTROLLER_TOPIC,
        metavar="TOPIC",
        help=f"Bare topic of the headset controller relay (vr_link teleop_dds Joy_ layout: record_toggle_count, "
        f"session_id, connected, 14 controller axes) read by episode recorders such as the hit-tasks Isaac bridge. "
        f"Default {DEFAULT_CONTROLLER_TOPIC}; published while the skeleton is connected.",
    )
    dds.add_argument("--no_controller_dds", action="store_true", help="Do not relay the headset controller state / recording toggle on DDS.")
    dds.add_argument(
        "--motion_feedback_dds_topic",
        type=str,
        default=DEFAULT_MOTION_FEEDBACK_TOPIC,
        metavar="TOPIC",
        help=f"Bare topic of the motion feedback (vr_link teleop_dds Joy_ layout: converging flag, per-arm hold; the "
        f"progress axis is deprecated and sent as 0) that vr-link-stream turns into Signals for the headset HUD. "
        f"Default {DEFAULT_MOTION_FEEDBACK_TOPIC}.",
    )
    dds.add_argument("--no_motion_feedback_dds", action="store_true", help="Do not publish the motion feedback on DDS.")

    walk = parser.add_argument_group("walk velocity (cmd_vel from the thumbsticks, robot walk mode)")
    walk.add_argument("--no_walk_dds", action="store_true", help="Do not publish cmd_vel (thumbsticks ignored).")
    walk.add_argument("--cmd_vel_dds_topic", type=str, default=DEFAULT_CMD_VEL_TOPIC, help="Bare TwistStamped topic (resolved under the namespace).")
    walk.add_argument("--walk_max_linear", type=float, default=DEFAULT_MAX_LINEAR, help="Walk speed (vx, vy) at full left-stick deflection (m/s); gamepad kMaxLinear.")
    walk.add_argument("--walk_max_yaw_rate", type=float, default=DEFAULT_MAX_YAW_RATE, help="Turn rate at full right-stick deflection (rad/s); gamepad kMaxAngular.")
    walk.add_argument("--walk_deadzone", type=float, default=DEFAULT_DEADZONE, help="Stick deadzone in [0, 1): radial on the left stick, scalar on the right; gamepad kDeadzone.")
    walk.add_argument("--walk_invert_lateral", action="store_true", help="Flip the left-stick x -> vy sign.")
    walk.add_argument("--walk_invert_yaw", action="store_true", help="Flip the right-stick x -> yaw rate sign.")
    walk.add_argument(
        "--walk_stream_idle",
        action="store_true",
        help="Stream cmd_vel for the whole Active time, zeros included (behaviour before 2026-12-01). Idle zeros "
        "overwrite the phone app or gamepad walk command on the robot.",
    )

    converge = parser.add_argument_group("convergence ramp (reference starts at the robot's measured pose)")
    converge.add_argument("--no_converge", action="store_true", help="Disable the ramp: the reference jumps to the operator as before.")
    converge.add_argument(
        "--converge_seconds", type=float, default=1.0,
        help="Shortest smoothstep blend time from LowState to the live reference. The ramp ends as soon as every joint is "
        "within the settle tolerance; for a large gap the blend is stretched so that the joint with the largest gap "
        "peaks at the rate cap and all joints move in step.",
    )
    converge.add_argument("--converge_max_rad_s", type=float, default=0.6, help="Per-joint rate cap while converging (0 = no cap).")
    converge.add_argument(
        "--converge_per_joint", action="store_true",
        help="Do not stretch the blend: fixed --converge_seconds, each joint capped on its own (the behaviour before the "
        "in-step ramp; joints with small gaps arrive first).",
    )
    converge.add_argument(
        "--converge_joints", choices=CONVERGE_JOINT_SETS, default="upper",
        help="Joints the ramp shapes. upper (default): shoulders, elbows, wrists and neck; the waist and leg reference "
        "follows the operator at once, without a ramp. all: every joint (the behaviour before 2026-11-26).",
    )
    converge.add_argument(
        "--no_converge_root", action="store_true",
        help="Leave the root pose (torso tilt and height) at the operator's live value while the joints ramp, instead of "
        "recomputing it from the ramped joints with the feet kept on the live reference's feet. Only matters with "
        "--converge_joints all: with upper no leg joint is ramped and the root is live anyway.",
    )
    converge.add_argument(
        "--no_resume_anchor", action="store_true",
        help="Do not align the operator's heading and position at a Start/Resume to the last retargeted skeleton: a turn "
        "or a walk while paused then reaches the reference as a jump.",
    )
    converge.add_argument("--converge_hand_rate", type=float, default=1.0, help="Normalized hand command rate cap (1/s) while converging.")
    converge.add_argument("--lowstate_max_age", type=float, default=0.5, help="A trigger with an older LowState waits, holding the reference, until a fresh one arrives (seconds).")
    converge.add_argument("--lowstate_dds_topic", type=str, default=DEFAULT_LOWSTATE_TOPIC, help="Bare LowState topic (robot joint positions).")
    converge.add_argument("--robotstate_dds_topic", type=str, default=DEFAULT_ROBOTSTATE_TOPIC, help="Bare RobotState topic (control mode).")

    hold = parser.add_argument_group("arm hold (bare hand untracked)")
    hold.add_argument("--arm_hold", choices=("on", "off"), default="on", help="Freeze an arm's 7 joints while its bare hand is untracked or its body joints are invalid.")
    hold.add_argument("--arm_hold_release_s", type=float, default=0.2, help="Hand must be tracked this long before the hold releases.")
    hold.add_argument("--arm_hold_release_rad_s", type=float, default=0.5, help="Rate cap of the release ramp back to the live reference.")

    viewer = parser.add_argument_group("Viewer (operator PC, display only)")
    viewer.add_argument(
        "--no_viewer",
        action="store_true",
        help="Do not open the MuJoCo window that shows the published reference pose and the GMR IK targets (scaled human "
        "skeleton). The window runs inside this process (keep it open during a session) and is skipped on a host "
        "without a display.",
    )
    viewer.add_argument("--viewer_fps", type=float, default=DEFAULT_VIEWER_FPS, help="Viewer update rate (Hz); the loop rate is unchanged.")

    parser.add_argument("--measure_fps", action="store_true", help="Print solve rate, IK time and output counters every 2 s.")
    parser.add_argument("--log_level", type=str, default="INFO")
    return parser.parse_args(argv)


def _build_reference_frame(
    builder: RetargetFramePayloadBuilder,
    qpos: np.ndarray,
    now: float,
    status: ConvergeStatus,
    tick: SourceTick | None = None,
    session_id: str | None = None,
) -> dict:
    # A ramp starts at measured joints, potentially jumping from the previous
    # reference. Do not differentiate across that replacement. Reset only on
    # the start edge so velocity feedback resumes while the ramp continues.
    if status.trigger is not None:
        builder.reset()
    if tick is None or tick.source_ns is None:
        return builder.build(qpos, now)
    # One source_session_id per continuous headset clock: the consumer restarts its history when it changes.
    return builder.build(qpos, now, source_timestamp_ns=tick.source_ns, source_session_id=f"{session_id}:{tick.segment}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=args.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.target_fps <= 0.0:
        raise SystemExit("--target_fps must be positive.")
    # One reference transport per session, fixed by the target: CycloneDDS for isaac, ROS 2 otherwise.
    dds_reference = reference_over_dds(args.target)
    if dds_reference and args.no_dds:
        raise SystemExit(f"--target {args.target} publishes the motion reference over CycloneDDS: it cannot run with --no_dds.")
    if dds_reference and not args.retarget_dds_topic:
        raise SystemExit("--retarget_dds_topic must not be empty.")
    if not args.no_dds and not args.dds_namespace:
        raise SystemExit("--dds_namespace is required (robot-unit namespace); pass --no_dds for a ROS-only session.")
    if not args.no_dds and args.finger_source == "none":
        raise SystemExit("DDS hand output needs a finger source other than 'none' (or pass --no_dds).")
    if not args.no_viewer and not args.viewer_fps > 0.0:
        raise SystemExit("--viewer_fps must be positive.")
    velocity_lpf_hz = args.velocity_lpf_hz if args.velocity_lpf_hz > 0.0 else None

    from general_motion_retargeting import GeneralMotionRetargeting
    from loop_rate_limiters import RateLimiter

    gmr = GeneralMotionRetargeting(
        src_human="xrobot",
        tgt_robot=args.robot,
        actual_human_height=args.actual_human_height,
        verbose=False,
    )
    # Reference timing: one frame per new headset record, on the headset clock (uplink/source_timing.py).
    timeline = SourceTimeline(enabled=not args.no_source_timing)
    frame_session_id = uuid.uuid4().hex if timeline.enabled else None  # record_meta.session_id of this run
    builder = RetargetFramePayloadBuilder(
        gmr.model,
        robot_name=args.robot,
        target_fps=args.target_fps,
        velocity_lpf_hz=velocity_lpf_hz,
        zero_velocity_frames=args.zero_velocity_frames,
        session_id=frame_session_id,
    )
    neck = NeckOverride(
        gmr.model,
        yaw_sign=-1.0 if args.invert_neck_yaw else 1.0,
        pitch_sign=-1.0 if args.invert_neck_pitch else 1.0,
    )
    hands = HandTargets(args.finger_source)
    # Arm hold needs a per-hand source decision even when the finger command is off.
    hold_arbiter = HandSourceArbiter(None) if not hands.enabled else None
    events = ControllerEvents(enabled=not args.no_mode_events)
    try:
        walk = ThumbstickWalk(
            max_linear=args.walk_max_linear,
            max_yaw_rate=args.walk_max_yaw_rate,
            deadzone=args.walk_deadzone,
            invert_lateral=args.walk_invert_lateral,
            invert_yaw=args.walk_invert_yaw,
        )
        walk_stream = WalkStream(stream_idle=args.walk_stream_idle)
    except ValueError as exc:
        raise SystemExit(f"--walk_*: {exc}") from exc
    arm_hold = ArmHold(
        gmr.model,
        enabled=args.arm_hold == "on",
        release_stable_s=args.arm_hold_release_s,
        release_rate=args.arm_hold_release_rad_s,
    )
    converge = ConvergeGate(
        np.arange(FREE_JOINT_QPOS_SIZE, builder.nq),
        duration_s=args.converge_seconds,
        max_rate=args.converge_max_rad_s,
        hand_rate=args.converge_hand_rate,
        lowstate_max_age_s=args.lowstate_max_age,
        enabled=not args.no_converge and not args.no_dds,
        in_step=not args.converge_per_joint,
        model=None if args.no_converge_root else gmr.model,
        ramp_indices=converge_qpos_indices(gmr.model, args.converge_joints),
    )
    anchor = OperatorFrameAnchor(enabled=not args.no_resume_anchor)
    logger.info(
        "GMR %s: nq=%d dof=%d keybodies=%d; neck override -> qpos%s (ranges %s); fingers=%s; arm hold %s (release after %.2f s, %.2f rad/s); "
        "convergence ramp %s (%s: %d of %d joints, %.1f s, %.2f rad/s cap, hand %.2f/s, LowState max age %.2f s, "
        "joints %s, root %s); resume anchor %s",
        args.robot,
        builder.nq,
        builder.dof_count,
        len(builder.body_names),
        list(neck.qpos_addresses),
        [tuple(round(v, 3) for v in r) for r in neck.ranges],
        hands.source,
        "on" if arm_hold.enabled else "off",
        args.arm_hold_release_s,
        args.arm_hold_release_rad_s,
        "on" if converge.enabled else ("off (--no_converge)" if args.no_converge else "off (needs DDS LowState; --no_dds)"),
        args.converge_joints,
        converge.ramp_indices.size,
        converge.hinge_indices.size,
        args.converge_seconds,
        args.converge_max_rad_s,
        args.converge_hand_rate,
        args.lowstate_max_age,
        "per joint (--converge_per_joint)" if args.converge_per_joint else "in step",
        "feet-anchored" if converge.root_follows_ramp else "live",
        "on" if anchor.enabled else "off (--no_resume_anchor)",
    )

    # Init order: viewer (unless --no_viewer) -> DDS channel -> service client (before any other reader) -> hand publisher ->
    # ref publisher -> feedback publisher -> LowState / RobotState readers -> ROS.
    viewer: ReferenceViewer | None = None
    channel: DdsChannel | None = None
    control: ControlModeClient | None = None
    hand_dds: HandCmdDdsPublisher | None = None
    walk_dds: CmdVelDdsPublisher | None = None
    retarget_dds: RetargetFrameDdsPublisher | None = None
    ref_dds: RefStateDdsPublisher | None = None
    controller_dds: ControllerStatePublisher | None = None
    feedback_dds: MotionFeedbackPublisher | None = None
    lowstate_dds: LowStateSubscriber | None = None
    mode_dds: RobotModeSubscriber | None = None
    ros: RetargetFrameRosPublisher | None = None
    device = None
    stop = False

    def _request_stop(signum, frame):  # noqa: ARG001
        nonlocal stop
        stop = True

    try:
        if not args.no_viewer:
            # First: with an unreachable display MuJoCo ends the process here, before anything is on the wire.
            viewer = ReferenceViewer.open(gmr, args.robot, fps=args.viewer_fps)
            if viewer is None:
                logger.warning("Viewer off: this host has no display (DISPLAY / WAYLAND_DISPLAY not set).")
            else:
                logger.info(
                    "Viewer on (%.0f Hz, display only; --no_viewer disables): reference pose + GMR IK targets. Keep the "
                    "window open during a session; closing it stalls this loop once for tens of ms.",
                    args.viewer_fps,
                )
        if not args.no_dds:
            try:
                channel = DdsChannel.create(
                    domain_id=args.dds_domain_id,
                    namespace=args.dds_namespace,
                    topic_naming=args.dds_topic_naming,
                    interface=args.dds_interface or "",
                )
            except ValueError as exc:
                raise SystemExit(f"--dds_*: {exc}") from exc
            if events.enabled:
                control = ControlModeClient(channel, timeout_ms=args.control_mode_timeout_ms)
            hand_dds = HandCmdDdsPublisher(channel, args.hand_dds_topic)
            logger.warning(
                "DDS ENABLED (domain %d, namespace %r, naming %s): HandCmd on %s at %.0f Hz (motor ids %s)%s. "
                "These are actuator/control-mode commands; ROBROS hardware approval is required. "
                "Nothing is published while the skeleton stream is lost.",
                args.dds_domain_id,
                args.dds_namespace,
                args.dds_topic_naming,
                hand_dds.resolved_topic,
                args.target_fps,
                list(MOTOR_IDS),
                f"; control-mode requests on {control.request_topic} (right B=low-level, right stick=hold, left stick=HOME)"
                if control is not None
                else "; control-mode requests disabled (--no_mode_events)",
            )
            if not args.no_walk_dds:
                walk_dds = CmdVelDdsPublisher(channel, args.cmd_vel_dds_topic)
                logger.warning(
                    "cmd_vel on %s at %.0f Hz %s, then %d stop samples (left stick vx/vy<=%.2f m/s; right stick "
                    "yaw<=%.2f rad/s; deadzone %.2f; gamepad layout): walks the robot in its walk mode.",
                    walk_dds.resolved_topic,
                    args.target_fps,
                    "while Active, zeros included (--walk_stream_idle)"
                    if walk_stream.stream_idle
                    else "while a stick is deflected and the headset Active, silent when idle",
                    walk_stream.stop_samples,
                    walk.max_linear,
                    walk.max_yaw_rate,
                    walk.deadzone,
                )
            if dds_reference:
                retarget_dds = RetargetFrameDdsPublisher(channel, args.retarget_dds_topic)
                retarget_dds.publish_active(False, stamp=time.time())
                logger.info(
                    "RetargetFrame DDS (whole-body reference + active, Joy_ type) on %s at %.0f Hz",
                    retarget_dds.resolved_topic,
                    args.target_fps,
                )
            if args.ref_dds_topic:
                ref_dds = RefStateDdsPublisher(channel, args.ref_dds_topic)
                logger.info(
                    "RefState (31 retargeted joints, MasterArmState type, display only) on %s at %.0f Hz",
                    ref_dds.resolved_topic,
                    args.target_fps,
                )
            if not args.no_controller_dds:
                controller_dds = ControllerStatePublisher(channel.sdk, args.controller_dds_topic)
                logger.info(
                    "Controller relay (headset recording toggle + buttons, Joy_ type, recorder input only) on %s at %.0f Hz",
                    channel.resolve(args.controller_dds_topic),
                    args.target_fps,
                )
            if not args.no_motion_feedback_dds:
                feedback_dds = MotionFeedbackPublisher(channel.sdk, args.motion_feedback_dds_topic)
                logger.info(
                    "Motion feedback (converging, arm hold; Joy_ type, HUD input only) on %s at %.0f Hz",
                    channel.resolve(args.motion_feedback_dds_topic),
                    args.target_fps,
                )
            if converge.enabled:
                converge.low_level_modes = low_level_modes_from_sdk(channel.sdk)
                lowstate_dds = LowStateSubscriber(channel, args.lowstate_dds_topic)
                mode_dds = RobotModeSubscriber(channel, args.robotstate_dds_topic)
                logger.info("Convergence ramp triggers: VRS1 teleop_state RESUMING, robot modes %s on %s", sorted(converge.low_level_modes), mode_dds.resolved_topic)
        else:
            logger.info(
                "DDS disabled (--no_dds): ROS frame only; hand command, controller buttons, RefState, the controller relay, "
                "the motion feedback and the convergence ramp (needs LowState) are off."
            )

        if not dds_reference:
            ros = RetargetFrameRosPublisher(
                domain_id=args.ros_domain_id, topic=args.ros_topic, active_topic=args.ros_active_topic, node_name=args.ros_node_name
            )
            logger.info("ROS 2 publisher %s on %s (domain %d, RELIABLE depth 1)", args.ros_node_name, args.ros_topic, args.ros_domain_id)
            ros.publish_active(False)
            logger.info("VR active state on %s (Bool, initial false, TRANSIENT_LOCAL depth 1)", args.ros_active_topic)
        else:
            logger.info("ROS 2 publisher not opened (--target %s): the motion reference goes out on CycloneDDS only.", args.target)

        if args.replay_vrs1 is not None:
            device = Vrs1FileSource(args.replay_vrs1)
            logger.info("Replaying %d VRS1 records from %s", len(device), args.replay_vrs1)
        else:
            device = open_live_device(args.pose_host, args.pose_port, args.stale_timeout)
            logger.info("Listening for the headset pose uplink on %s:%d", args.pose_host, args.pose_port)
        device.start()

        signal.signal(signal.SIGINT, _request_stop)
        signal.signal(signal.SIGTERM, _request_stop)

        rate = RateLimiter(frequency=args.target_fps, warn=False)
        was_connected = False
        sessions = ConnectionSessions()
        last_ros_error_log = 0.0
        last_dds_error_log = 0.0
        window_start = time.monotonic()
        window_count = 0
        window_ik_seconds = 0.0
        last_wait_log = time.monotonic()
        last_teleop_state = None
        last_active = False
        walk_command = WALK_STOP
        # Results of the last retargeted record. A tick that polls the same record again re-uses them for the DDS
        # outputs; status None forces a retarget (first tick after a (re)connection).
        status: ConvergeStatus | None = None
        qpos = None
        neck_yaw_pitch = None
        holding = (False, False)
        window_ticks = 0

        while not stop:
            state = device.advance(0.0)
            connected = skeleton_complete(state)
            session_id = sessions.update(connected)
            connected_edge = connected and not was_connected
            if connected != was_connected:
                logger.info("VR skeleton %s", "connected" if connected else "lost; publishing stopped, consumers hold")
                was_connected = connected
            if connected and state.teleop_state != last_teleop_state:
                logger.info("headset teleop_state %s", state.teleop_state.name)
                last_teleop_state = state.teleop_state

            active = connected and state.teleop_state == TeleopState.ACTIVE
            if active != last_active:
                # The edge is delivered once every open transport took it. A failed publish leaves
                # last_active unchanged, so the same edge is published again on the next tick.
                delivered = True
                if retarget_dds is not None:
                    try:
                        retarget_dds.publish_active(active, stamp=time.time())
                    except Exception as exc:
                        delivered = False
                        logger.warning("DDS active state publish failed: %s", exc)
                if ros is not None:
                    try:
                        ros.publish_active(active)
                    except Exception as exc:
                        delivered = False
                        logger.warning("ROS active state publish failed: %s", exc)
                if delivered:
                    last_active = active
                    logger.info("VR active state %s", active)

            for event in events.update(connected, state):
                if control is not None:
                    control.request(event)
                logger.warning("controller event: %s%s", event, "" if control is not None else " (not sent: DDS off)")

            if walk_dds is not None:
                # Stream only while a stick is deflected, then a stop burst (release, pause, skeleton lost):
                # the robot has one walk buffer for every source, so idle zeros would override the phone app.
                walk_command = walk.command(state, active) if connected else WALK_STOP
                walk_sample = walk_stream.step(walk_command, active)
                if walk_sample is not None:
                    try:
                        walk_dds.publish(walk_sample, time.time())
                    except Exception as exc:
                        if time.time() - last_dds_error_log > 2.0:
                            logger.warning("cmd_vel DDS publish failed: %s", exc)
                            last_dds_error_log = time.time()

            if not connected:
                builder.reset()
                hands.reset()
                arm_hold.reset()
                converge.reset()
                anchor.reset()
                timeline.reset()
                status = None
                last_teleop_state = None
                if hold_arbiter is not None:
                    hold_arbiter.reset()
                if time.monotonic() - last_wait_log >= 5.0:
                    # A TCP client may be attached without sending VRS1 records yet:
                    # the headset streams poses only once its start countdown reaches Active.
                    logger.info(
                        "Waiting for fresh VRS1 poses on port %d (no valid record within %.1fs); nothing is published",
                        args.pose_port,
                        args.stale_timeout,
                    )
                    last_wait_log = time.monotonic()
                rate.sleep()
                continue

            now = time.time()
            # The headset sends at its own frame rate, below the loop rate: most ticks poll the record of the previous
            # tick again. Only a new record is retargeted, shaped and published as a reference frame (its velocities
            # are differenced on the headset clock); the DDS outputs keep the loop rate on every tick.
            tick = timeline.update(getattr(state, "source_timestamp_ns", 0))
            fresh = tick.fresh or status is None
            if connected_edge:
                logger.info(
                    "reference timing: %s",
                    "one frame per headset record, velocities on the headset clock"
                    if tick.source_ns is not None
                    else "every loop tick on the host clock (%s)"
                    % ("--no_source_timing" if not timeline.enabled else "the sender provides no timestamp_ns"),
                )

            hand_values = hands.update(state)
            if hands.enabled:
                hand_sources = dict(zip(SIDES, hands.active_sources))
            else:
                hand_sources = {
                    "left": hold_arbiter.decide("left", state.left_hand, state.left_input),
                    "right": hold_arbiter.decide("right", state.right_hand, state.right_input),
                }

            if fresh:
                ik_start = time.perf_counter()
                # A Start/Resume keeps the operator's heading and position where the last retargeted skeleton had them
                # (one rigid horizontal transform, re-fixed on the resume edge), so the reference shows no jump for a
                # turn or a walk made while paused. Posture differences are left to the convergence ramp below.
                human = anchor.update(
                    build_human_data(state), teleop_state=state.teleop_state, resume_count=state.resume_count
                )
                qpos = gmr.retarget(human, offset_to_ground=True)
                window_ik_seconds += time.perf_counter() - ik_start
                window_count += 1

                neck_yaw_pitch = neck.apply(qpos, head_relative_neck_angles(state))

                # Reference shaping, in this order: arm hold (per side) then the convergence ramp (--converge_joints).
                holding = arm_hold.update(
                    qpos,
                    now=now,
                    requests={side: ArmHold.hold_requested(state, side, hand_sources[side]) for side in SIDES},
                )
                mode_sample = mode_dds.latest() if mode_dds is not None else None
                status = converge.update(
                    qpos,
                    now=now,
                    teleop_state=state.teleop_state,
                    connected_edge=connected_edge,
                    robot_mode=mode_sample[0] if mode_sample is not None else None,
                    lowstate=lowstate_dds.latest() if lowstate_dds is not None else None,
                    resume_count=state.resume_count,
                )
            # While a trigger waits for a fresh LowState, qpos is the held reference and the hand command the held one
            # (None, like the frame below, when there is no earlier output to hold).
            hand_values = converge.shape_hand(hand_values, now)

            if feedback_dds is not None:
                try:
                    feedback_dds.publish(
                        MotionFeedbackSample(
                            converging=status.converging,
                            converge_progress=0.0,  # deprecated axis (vr_link 2026-10-21): the HUD shows the flag only
                            arm_hold_left=holding[0],
                            arm_hold_right=holding[1],
                            stamp_ns=int(now * 1e9),
                            # The headset leaves Resuming for Active when this equals its VRState.resume_count.
                            converged_resume_count=status.converged_resume_count,
                        )
                    )
                except Exception as exc:
                    if now - last_dds_error_log > 2.0:
                        logger.warning("Motion feedback DDS publish failed: %s", exc)
                        last_dds_error_log = now
            if hand_dds is not None and hand_values is not None:
                try:
                    hand_dds.publish(hand_values)
                except Exception as exc:
                    if now - last_dds_error_log > 2.0:
                        logger.warning("HandCmd DDS publish failed: %s", exc)
                        last_dds_error_log = now
            if fresh and ref_dds is not None and status.publish:
                # After the neck override so the headset's FK sees the same neck the policy is told.
                try:
                    ref_dds.publish(qpos[FREE_JOINT_QPOS_SIZE:], now)
                except Exception as exc:
                    if now - last_dds_error_log > 2.0:
                        logger.warning("RefState DDS publish failed: %s", exc)
                        last_dds_error_log = now
            if controller_dds is not None:
                # Same wall-clock sample as the RefState stamp; only while connected, like every other output.
                try:
                    controller_dds.publish(
                        controller_sample_from_vr_state(state, session_id=session_id, connected=True, stamp_ns=int(now * 1e9))
                    )
                except Exception as exc:
                    if now - last_dds_error_log > 2.0:
                        logger.warning("Controller relay DDS publish failed: %s", exc)
                        last_dds_error_log = now

            if fresh and status.publish:
                # One frame per new headset record, built once for both transports. A build failure is
                # logged and skipped like a publish failure, so the session keeps running.
                frame: dict | None = None
                try:
                    frame = _build_reference_frame(builder, qpos, now, status, tick, frame_session_id)
                except Exception as exc:
                    if now - last_ros_error_log > 2.0:
                        logger.warning("Reference frame build failed: %s", exc)
                        last_ros_error_log = now
                if frame is not None and retarget_dds is not None:
                    try:
                        retarget_dds.publish(frame, active=active, stamp=now)
                    except Exception as exc:
                        if now - last_dds_error_log > 2.0:
                            logger.warning("RetargetFrame DDS publish failed: %s", exc)
                            last_dds_error_log = now
                if frame is not None and ros is not None:
                    try:
                        ros.publish(to_ros_payload(frame))
                    except Exception as exc:
                        if now - last_ros_error_log > 2.0:
                            logger.warning("ROS frame publish failed: %s", exc)
                            last_ros_error_log = now

            if fresh and viewer is not None:
                # After every output of the tick. Decimated, never raises; turns itself off on a closed window.
                viewer.update(qpos, gmr.scaled_human_data)

            window_ticks += 1
            if args.measure_fps:
                elapsed = time.monotonic() - window_start
                if elapsed >= 2.0:
                    neck_text = (
                        "n/a"
                        if neck_yaw_pitch is None
                        else f"yaw {math.degrees(neck_yaw_pitch[0]):.1f} pitch {math.degrees(neck_yaw_pitch[1]):.1f} deg"
                    )
                    hands_text = ""
                    if hands.enabled and hand_values is not None:
                        left_source, right_source = hands.active_sources
                        hands_text = f", hands L:{left_source} R:{right_source} q_right={np.round(hand_values[:6], 2).tolist()}"
                        if hand_dds is not None:
                            hands_text += f", HandCmd written {hand_dds.published} (rejected {hand_dds.rejected})"
                    if walk_dds is not None:
                        hands_text += (
                            f", cmd_vel vx={walk_command.vx:.2f} vy={walk_command.vy:.2f} yaw={walk_command.yaw_rate:.2f} "
                            f"written {walk_dds.published} (rejected {walk_dds.rejected})"
                        )
                    if retarget_dds is not None:
                        hands_text += f", RetargetDDS written {retarget_dds.published} (rejected {retarget_dds.rejected})"
                    if ref_dds is not None:
                        hands_text += f", RefState written {ref_dds.published} (rejected {ref_dds.rejected})"
                    if controller_dds is not None:
                        hands_text += (
                            f", Controller written {controller_dds.published} (rejected {controller_dds.rejected}, "
                            f"session {session_id}, toggle_count {state.record_toggle_count})"
                        )
                    control_text = (
                        f", mode requests ok {control.succeeded} failed {control.failed} dropped {control.dropped}"
                        if control is not None
                        else ""
                    )
                    if status.waiting:
                        converge_text = "WAITING for LowState (reference %s)" % ("held" if status.publish else "not published")
                    elif status.converging:
                        converge_text = "ACTIVE (blend %.0f%%, residual %.3f rad)" % (100 * status.progress, status.residual)
                    else:
                        converge_text = "idle"
                    shaping_text = (
                        f", teleop_state {state.teleop_state.name}, resume_count {state.resume_count} "
                        f"(acknowledged {status.converged_resume_count}), converge {converge_text}"
                        f" (started {converge.started}, deferred {converge.deferred}), arm hold L:{int(holding[0])} R:{int(holding[1])}"
                        f", resume anchor yaw {math.degrees(anchor.yaw):.1f} deg (re-anchored {anchor.realigned})"
                    )
                    if lowstate_dds is not None:
                        sample = lowstate_dds.latest()
                        shaping_text += f", LowState {'none' if sample is None else '%.2fs old' % sample[1]}"
                    if mode_dds is not None:
                        sample = mode_dds.latest()
                        shaping_text += f", robot mode {'none' if sample is None else sample[0]}"
                    viewer_text = ""
                    if viewer is not None:
                        if viewer.active:
                            viewer_updates, viewer_mean_s, viewer_max_s = viewer.take_stats()
                            viewer_text = f", viewer {viewer_updates} updates ({1e3 * viewer_mean_s:.2f} ms avg, {1e3 * viewer_max_s:.2f} ms max)"
                        else:
                            viewer_text = ", viewer off"
                    logger.info(
                        # solve = headset records retargeted (the headset's record rate); loop = poll / DDS rate.
                        "solve %.1f Hz (loop %.1f Hz), IK %.1f ms avg, ROS frames %d (subscribers %d), DDS retarget %d, "
                        "neck %s%s%s%s%s",
                        window_count / elapsed,
                        window_ticks / elapsed,
                        1e3 * window_ik_seconds / max(1, window_count),
                        0 if ros is None else ros.published,
                        0 if ros is None else ros.subscription_count(),
                        0 if retarget_dds is None else retarget_dds.published,
                        neck_text,
                        hands_text,
                        control_text,
                        shaping_text,
                        viewer_text,
                    )
                    window_start = time.monotonic()
                    window_count = 0
                    window_ticks = 0
                    window_ik_seconds = 0.0
            rate.sleep()
    finally:
        # Teardown: input -> service worker -> hand publisher -> walk stop + publisher -> ref publisher -> controller
        # relay -> DDS channel -> ROS -> viewer (last: it waits for the render thread).
        if device is not None:
            device.close()
        events.enabled = False
        if control is not None:
            control.close()
        if hand_dds is not None:
            hand_dds.close()
        if walk_dds is not None:
            # Rest of the stop burst, back to back (all of it when a stick was still deflected).
            for _ in range(walk_stream.stops_owed):
                try:
                    walk_dds.publish(WALK_STOP, time.time())
                except Exception as exc:
                    logger.warning("cmd_vel stop publish failed: %s", exc)
                    break
            walk_dds.close()
        if retarget_dds is not None:
            try:
                retarget_dds.publish_active(False, stamp=time.time())
            except Exception as exc:
                logger.warning("DDS active state shutdown publish failed: %s", exc)
            retarget_dds.close()
        if ref_dds is not None:
            ref_dds.close()
        if controller_dds is not None:
            controller_dds.close()
        if feedback_dds is not None:
            feedback_dds.close()
        if lowstate_dds is not None:
            lowstate_dds.close()
        if mode_dds is not None:
            mode_dds.close()
        if channel is not None:
            channel.release()
        if ros is not None:
            published = ros.published
            try:
                ros.publish_active(False)
            except Exception as exc:
                logger.warning("ROS active state shutdown publish failed: %s", exc)
            ros.close()
            logger.info("Stopped after %d published ROS frames.", published)
        if viewer is not None:
            viewer.close()
    return 0


__all__ = ["DEFAULT_ROBOT", "main", "parse_args"]
