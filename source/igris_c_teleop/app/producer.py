"""Retarget headset poses and publish the motion reference over SDK DDS.

Robot topics share the selected DDS domain, namespace, and topic naming.

Pipeline
  The headset sends poses and controller state over TCP (vr_link protocol 3
  uplink, port 9102 by default). GMR retargets each new headset record, and the neck override uses
  the head pose to set the neck targets. --no_source_timing publishes on every
  loop tick.
  Arm hold freezes an arm while its bare hand is untracked. The convergence
  ramp starts from measured robot joints on Start, Resume, or entry into
  low-level control. It ramps arms and neck by default. Use --converge_joints
  all to include the waist and legs.

DDS outputs
  teleop/retarget_frame carries the reference pose and active state. The
    default format is v2 for inference and v1 for the existing Isaac Sim
    receiver. Set --retarget_dds_version to select a format explicitly.
  handcmd carries the finger targets directly to the robot.
  cmd_vel carries the thumbstick walking commands. --no_walk_dds disables it.
  service/control_mode/request carries controller button requests.
  gmr/refstate is an optional pose for the headset overlay (--ref_dds_topic).
  vr/controller relays controller state and recording toggles to recorders.
  teleop/motion_feedback sends convergence and arm-hold state to the headset
    through the stream (app/stream.py).
  teleop/retarget_preview carries the pose the headset's live preview skeleton
    would give while stopped or paused (display only, --no_preview disables).

Live startup
  1. Start the robot controller and DDS bridge.
  2. Run the full session from the teleop repository.
     pixi run --locked teleop -- --dds_namespace <namespace> --dds_domain_id <domain> --target robot
  3. Start inference from the inference repository.
     pixi run --locked run --config <profile>/params.yaml
  4. Put the headset in Active and look for "VR skeleton connected".
  Match the DDS namespace and domain across the producer, inference, and robot.
  The local MuJoCo viewer displays the published pose and GMR targets when a
  display is available. Use --no_viewer to disable it.

Controller inputs
  Right B requests low-level joint control. Right thumbstick click requests
  joint position hold. Left thumbstick click requests the HOME preset. Each
  request is sent once per press. --no_mode_events disables these requests.
  Right A controls Start, Pause, and Resume on the headset.

  While Active, the left stick maps to forward and lateral velocity and the
  right stick maps to yaw rate. By default, cmd_vel streams while a stick is
  deflected, then sends five zero samples on release, pause, disconnect, or
  exit. The idle stream is silent so a phone app or gamepad can send commands.
  --walk_stream_idle streams velocity throughout Active, including idle zeros.

Reference-only playback
  Use --reference_only with --replay to publish poses without hand,
  walking, or mode commands. The replay task sets up a loopback namespace.
     pixi run --locked replay -- path/to/recording.vrl3
  A protocol 2 recording (.vrs1) is refused.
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

from ..link.messages.teleop_dds import CONTROLLER_TOPIC as DEFAULT_CONTROLLER_TOPIC
from ..link.messages.teleop_dds import MOTION_FEEDBACK_TOPIC as DEFAULT_MOTION_FEEDBACK_TOPIC
from ..link.messages.teleop_dds import RETARGET_PREVIEW_TOPIC as DEFAULT_RETARGET_PREVIEW_TOPIC
from ..link.messages.teleop_dds import MotionFeedbackSample, controller_sample_from_vr_state
from ..link.network.dds.teleop import ControllerStatePublisher, MotionFeedbackPublisher, RetargetPreviewPublisher
from ..link.types import TeleopState
from ..retarget.gmr.hand_retarget.igris_c_hand_command import HandSourceArbiter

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
from ..retarget.preview import DEFAULT_PREVIEW_FPS, RetargetPreview
from ..retarget.retarget_frame import FREE_JOINT_QPOS_SIZE, RetargetFramePayloadBuilder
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
from ..uplink.headset_source import (
    DEFAULT_POSE_PORT,
    RecordingFileSource,
    build_human_data,
    open_live_device,
    skeleton_complete,
)
from .targets import DEFAULT_TARGET, TARGETS, is_simulator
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
        help="Robot or simulator target. Isaac defaults to the v1 reference format.",
    )
    vr = parser.add_argument_group("headset input")
    vr.add_argument("--pose_host", type=str, default="0.0.0.0", help="Interface the uplink listener binds to.")
    vr.add_argument(
        "--pose_port", type=int, default=DEFAULT_POSE_PORT, help="TCP port the headset's uplink connects to."
    )
    vr.add_argument(
        "--stale_timeout",
        type=float,
        default=0.5,
        help="Seconds without a headset record before the device counts as disconnected.",
    )
    vr.add_argument(
        "--replay",
        type=Path,
        default=None,
        help="Loop an uplink recording (protocol 3 records) instead of listening for the headset.",
    )

    retarget = parser.add_argument_group("retargeting")
    retarget.add_argument("--robot", type=str, default=DEFAULT_ROBOT, help="GMR target robot.")
    retarget.add_argument("--actual_human_height", type=float, default=1.65, help="Operator height passed to GMR (m).")
    retarget.add_argument(
        "--target_fps",
        type=float,
        default=100.0,
        help="Loop rate (Hz): the headset is polled and the DDS outputs are written at this rate. The reference "
        "frame is retargeted and published once per new headset record (see --no_source_timing).",
    )
    retarget.add_argument(
        "--no_source_timing",
        action="store_true",
        help="Timing as before 2026-11-26: retarget and publish the newest record on every loop tick, velocities "
        "from the host clock, no session_id / source_timestamp_ns / source_session_id in record_meta.",
    )
    retarget.add_argument(
        "--velocity_lpf_hz",
        type=float,
        default=8.0,
        help="First-order LPF cutoff for published velocities; 0 disables.",
    )
    retarget.add_argument(
        "--zero_velocity_frames", type=int, default=10, help="Frames after (re)connection that publish zero velocities."
    )
    retarget.add_argument(
        "--invert_neck_yaw", action="store_true", help="Negate the HMD-derived neck yaw before publishing."
    )
    retarget.add_argument(
        "--invert_neck_pitch", action="store_true", help="Negate the HMD-derived neck pitch before publishing."
    )
    retarget.add_argument(
        "--finger_source",
        choices=FINGER_SOURCES,
        default="auto",
        help="auto (default): per hand, hand-tracking finger curl while tracked, controller grip while the headset "
        "reports the controller tracked (in hand) or once controller input appears, hold otherwise; hand/grip: force "
        "one source; none: no hand command.",
    )

    dds = parser.add_argument_group("SDK DDS")
    dds.add_argument(
        "--reference_only",
        action="store_true",
        help="Publish only the motion reference. Disable hand and walking commands, mode requests, and other outputs.",
    )
    dds.add_argument("--dds_domain_id", type=int, default=0)
    dds.add_argument(
        "--dds_namespace",
        type=str,
        default=None,
        help="Robot or simulator namespace. Match the inference profile.",
    )
    dds.add_argument(
        "--dds_interface",
        type=str,
        default=None,
        help="Pin CycloneDDS to one network interface (e.g. 'lo' for same-PC simulator loopback); unset honours $CYCLONEDDS_URI / defaults.",
    )
    dds.add_argument(
        "--dds_topic_naming",
        choices=TOPIC_NAMINGS,
        default="native",
        help="Must match the robot's igris_c.network.dds_topic_naming.",
    )
    dds.add_argument(
        "--hand_dds_topic",
        type=str,
        default=DEFAULT_HAND_TOPIC,
        help="Bare HandCmd topic (resolved under the namespace).",
    )
    dds.add_argument(
        "--control_mode_timeout_ms", type=int, default=3000, help="Service timeout per control-mode request."
    )
    dds.add_argument(
        "--no_mode_events", action="store_true", help="Ignore controller buttons (no control-mode requests)."
    )
    dds.add_argument(
        "--retarget_dds_version",
        type=int,
        choices=(1, 2),
        help="Reference format. Defaults to v1 for existing Isaac receivers and v2 for the inference node.",
    )
    dds.add_argument(
        "--retarget_dds_topic",
        default=DEFAULT_RETARGET_TOPIC,
        help=f"Bare reference topic (default: {DEFAULT_RETARGET_TOPIC}).",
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
    dds.add_argument(
        "--no_controller_dds",
        action="store_true",
        help="Do not relay the headset controller state / recording toggle on DDS.",
    )
    dds.add_argument(
        "--motion_feedback_dds_topic",
        type=str,
        default=DEFAULT_MOTION_FEEDBACK_TOPIC,
        metavar="TOPIC",
        help=f"Bare topic of the motion feedback (link teleop_dds Joy_ layout: converging flag, per-arm hold; the "
        f"progress axis is deprecated and sent as 0) that the stream turns into Signals for the headset HUD. "
        f"Default {DEFAULT_MOTION_FEEDBACK_TOPIC}.",
    )
    dds.add_argument("--no_motion_feedback_dds", action="store_true", help="Do not publish the motion feedback on DDS.")
    dds.add_argument(
        "--preview_dds_topic",
        type=str,
        default=DEFAULT_RETARGET_PREVIEW_TOPIC,
        metavar="TOPIC",
        help=f"Bare topic of the retarget preview (link teleop_dds Joy_ layout: 31 joints + base pose) that the "
        f"stream relays to the headset. Display only; no robot-side reader. Default {DEFAULT_RETARGET_PREVIEW_TOPIC}.",
    )
    dds.add_argument(
        "--no_preview",
        action="store_true",
        help="Do not retarget the headset's preview skeleton (OperatorState.preview, vr_link 3.1) and do not publish "
        "the retarget preview. The preview runs on its own retargeting instance outside Resuming / Active.",
    )
    dds.add_argument(
        "--preview_fps",
        type=float,
        default=DEFAULT_PREVIEW_FPS,
        help=f"Upper rate of the retarget preview (Hz). Default {DEFAULT_PREVIEW_FPS:.0f}.",
    )

    walk = parser.add_argument_group("walk velocity (cmd_vel from the thumbsticks, robot walk mode)")
    walk.add_argument("--no_walk_dds", action="store_true", help="Do not publish cmd_vel (thumbsticks ignored).")
    walk.add_argument(
        "--cmd_vel_dds_topic",
        type=str,
        default=DEFAULT_CMD_VEL_TOPIC,
        help="Bare TwistStamped topic (resolved under the namespace).",
    )
    walk.add_argument(
        "--walk_max_linear",
        type=float,
        default=DEFAULT_MAX_LINEAR,
        help="Walk speed (vx, vy) at full left-stick deflection (m/s); gamepad kMaxLinear.",
    )
    walk.add_argument(
        "--walk_max_yaw_rate",
        type=float,
        default=DEFAULT_MAX_YAW_RATE,
        help="Turn rate at full right-stick deflection (rad/s); gamepad kMaxAngular.",
    )
    walk.add_argument(
        "--walk_deadzone",
        type=float,
        default=DEFAULT_DEADZONE,
        help="Stick deadzone in [0, 1): radial on the left stick, scalar on the right; gamepad kDeadzone.",
    )
    walk.add_argument("--walk_invert_lateral", action="store_true", help="Flip the left-stick x -> vy sign.")
    walk.add_argument("--walk_invert_yaw", action="store_true", help="Flip the right-stick x -> yaw rate sign.")
    walk.add_argument(
        "--walk_stream_idle",
        action="store_true",
        help="Stream cmd_vel for the whole Active time, zeros included (behaviour before 2026-12-01). Idle zeros "
        "overwrite the phone app or gamepad walk command on the robot.",
    )

    converge = parser.add_argument_group("convergence ramp (reference starts at the robot's measured pose)")
    converge.add_argument(
        "--no_converge", action="store_true", help="Disable the ramp: the reference jumps to the operator as before."
    )
    converge.add_argument(
        "--no_reconnect_converge",
        action="store_true",
        help="Do not treat a skeleton (re)connection like a resume (the rule before 2026-12-10): a headset that stayed "
        "Active while its stream was lost for longer than --stale_timeout then gets no ramp, no operator frame "
        "re-anchoring, no hand rate limit and no resume id echo, and the reference jumps to the live pose.",
    )
    converge.add_argument(
        "--converge_seconds",
        type=float,
        default=1.0,
        help="Shortest smoothstep blend time from LowState to the live reference. The ramp ends as soon as every joint is "
        "within the settle tolerance; for a large gap the blend is stretched so that the joint with the largest gap "
        "peaks at the rate cap and all joints move in step.",
    )
    converge.add_argument(
        "--converge_max_rad_s", type=float, default=0.6, help="Per-joint rate cap while converging (0 = no cap)."
    )
    converge.add_argument(
        "--converge_per_joint",
        action="store_true",
        help="Do not stretch the blend: fixed --converge_seconds, each joint capped on its own (the behaviour before the "
        "in-step ramp; joints with small gaps arrive first).",
    )
    converge.add_argument(
        "--converge_joints",
        choices=CONVERGE_JOINT_SETS,
        default="upper",
        help="Joints the ramp shapes. upper (default): shoulders, elbows, wrists and neck; the waist and leg reference "
        "follows the operator at once, without a ramp. all: every joint (the behaviour before 2026-11-26).",
    )
    converge.add_argument(
        "--no_converge_root",
        action="store_true",
        help="Leave the root pose (torso tilt and height) at the operator's live value while the joints ramp, instead of "
        "recomputing it from the ramped joints with the feet kept on the live reference's feet. Only matters with "
        "--converge_joints all: with upper no leg joint is ramped and the root is live anyway.",
    )
    converge.add_argument(
        "--no_resume_anchor",
        action="store_true",
        help="Do not align the operator's heading and position at a Start/Resume to the last retargeted skeleton: a turn "
        "or a walk while paused then reaches the reference as a jump.",
    )
    converge.add_argument(
        "--converge_hand_rate", type=float, default=1.0, help="Normalized hand command rate cap (1/s) while converging."
    )
    converge.add_argument(
        "--lowstate_max_age",
        type=float,
        default=0.5,
        help="A trigger with an older LowState waits, holding the reference, until a fresh one arrives (seconds).",
    )
    converge.add_argument(
        "--lowstate_dds_topic",
        type=str,
        default=DEFAULT_LOWSTATE_TOPIC,
        help="Bare LowState topic (robot joint positions).",
    )
    converge.add_argument(
        "--robotstate_dds_topic",
        type=str,
        default=DEFAULT_ROBOTSTATE_TOPIC,
        help="Bare RobotState topic (control mode).",
    )

    hold = parser.add_argument_group("arm hold (bare hand untracked)")
    hold.add_argument(
        "--arm_hold",
        choices=("on", "off"),
        default="on",
        help="Freeze an arm's 7 joints while its bare hand is untracked or its body joints are invalid.",
    )
    hold.add_argument(
        "--arm_hold_release_s", type=float, default=0.2, help="Hand must be tracked this long before the hold releases."
    )
    hold.add_argument(
        "--arm_hold_release_rad_s",
        type=float,
        default=0.5,
        help="Rate cap of the release ramp back to the live reference.",
    )

    viewer = parser.add_argument_group("Viewer (operator PC, display only)")
    viewer.add_argument(
        "--no_viewer",
        action="store_true",
        help="Do not open the MuJoCo window that shows the published reference pose and the GMR IK targets (scaled human "
        "skeleton). The window runs inside this process (keep it open during a session) and is skipped on a host "
        "without a display.",
    )
    viewer.add_argument(
        "--viewer_fps",
        type=float,
        default=DEFAULT_VIEWER_FPS,
        help="Viewer update rate (Hz); the loop rate is unchanged.",
    )

    parser.add_argument(
        "--measure_fps", action="store_true", help="Print solve rate, IK time and output counters every 2 s."
    )
    parser.add_argument("--log_level", type=str, default="INFO")
    args = parser.parse_args(argv)
    if args.retarget_dds_version is None:
        args.retarget_dds_version = 1 if args.target == "isaac" else 2
    return args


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
    return builder.build(
        qpos, now, source_timestamp_ns=tick.source_ns, source_session_id=f"{session_id}:{tick.segment}"
    )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=args.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.target_fps <= 0.0:
        raise SystemExit("--target_fps must be positive.")
    if not args.retarget_dds_topic.strip():
        raise SystemExit("--retarget_dds_topic must not be empty.")
    if not args.dds_namespace:
        raise SystemExit("--dds_namespace is required.")
    if not args.reference_only and args.finger_source == "none":
        raise SystemExit("DDS hand output needs a finger source other than 'none' (or pass --reference_only).")
    if not args.no_viewer and not args.viewer_fps > 0.0:
        raise SystemExit("--viewer_fps must be positive.")
    # A recording replay has no preview: its output must stay what the recorded skeleton gives.
    preview_enabled = not args.no_preview and args.replay is None
    if preview_enabled and not args.preview_fps > 0.0:
        raise SystemExit("--preview_fps must be positive.")
    if preview_enabled and not args.preview_dds_topic.strip():
        raise SystemExit("--preview_dds_topic must not be empty (use --no_preview).")
    velocity_lpf_hz = args.velocity_lpf_hz if args.velocity_lpf_hz > 0.0 else None

    from loop_rate_limiters import RateLimiter

    from ..retarget.gmr import GeneralMotionRetargeting

    gmr = GeneralMotionRetargeting(
        src_human="vr",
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
    # Display only: the pose the live skeleton would give while stopped / paused, on a retargeting instance of its
    # own so the reference path's IK warm start is never touched (retarget/preview.py).
    preview: RetargetPreview | None = None
    if preview_enabled:
        preview = RetargetPreview(
            args.robot,
            actual_human_height=args.actual_human_height,
            fps=args.preview_fps,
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
        enabled=not args.no_converge and not args.reference_only,
        in_step=not args.converge_per_joint,
        model=None if args.no_converge_root else gmr.model,
        ramp_indices=converge_qpos_indices(gmr.model, args.converge_joints),
        reconnect_trigger=not args.no_reconnect_converge,
    )
    anchor = OperatorFrameAnchor(enabled=not args.no_resume_anchor)
    logger.info(
        "GMR %s: nq=%d dof=%d keybodies=%d; neck override -> qpos%s (ranges %s); fingers=%s; arm hold %s (release after %.2f s, %.2f rad/s); "
        "convergence ramp %s (%s: %d of %d joints, %.1f s, %.2f rad/s cap, hand %.2f/s, LowState max age %.2f s, "
        "joints %s, root %s); resume anchor %s; reconnection %s",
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
        "on"
        if converge.enabled
        else ("off (--no_converge)" if args.no_converge else "off (needs DDS LowState; --reference_only)"),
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
        "handled like a resume" if converge.reconnect_trigger else "not handled (--no_reconnect_converge)",
    )

    # Init order: viewer (unless --no_viewer) -> DDS channel -> service client (before any other reader) -> hand publisher ->
    # ref publisher -> feedback publisher -> LowState / RobotState readers.
    viewer: ReferenceViewer | None = None
    channel: DdsChannel | None = None
    control: ControlModeClient | None = None
    hand_dds: HandCmdDdsPublisher | None = None
    walk_dds: CmdVelDdsPublisher | None = None
    retarget_dds: RetargetFrameDdsPublisher | None = None
    ref_dds: RefStateDdsPublisher | None = None
    controller_dds: ControllerStatePublisher | None = None
    feedback_dds: MotionFeedbackPublisher | None = None
    preview_dds: RetargetPreviewPublisher | None = None
    lowstate_dds: LowStateSubscriber | None = None
    mode_dds: RobotModeSubscriber | None = None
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
        try:
            channel = DdsChannel.create(
                domain_id=args.dds_domain_id,
                namespace=args.dds_namespace,
                topic_naming=args.dds_topic_naming,
                interface=args.dds_interface or "",
            )
        except ValueError as exc:
            raise SystemExit(f"--dds_*: {exc}") from exc
        retarget_dds = RetargetFrameDdsPublisher(channel, args.retarget_dds_topic, version=args.retarget_dds_version)
        retarget_dds.publish_active(False, stamp=time.time())
        logger.info("Motion reference v%d on %s", args.retarget_dds_version, retarget_dds.resolved_topic)
        if preview is not None:
            preview_dds = RetargetPreviewPublisher(channel.sdk, args.preview_dds_topic)
            logger.info(
                "Retarget preview (31 joints + base, Joy_ type, display only; --no_preview disables) on %s, at most "
                "%.0f Hz, only while the headset sends a preview skeleton outside Resuming / Active",
                channel.resolve(args.preview_dds_topic),
                preview.fps,
            )

        if not args.reference_only:
            if events.enabled:
                # The simulator reset request is enabled for simulator targets only: nothing else answers it.
                control = ControlModeClient(
                    channel, timeout_ms=args.control_mode_timeout_ms, sim_reset=is_simulator(args.target)
                )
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
                logger.info(
                    "Convergence ramp triggers: headset teleop_state RESUMING, robot modes %s on %s",
                    sorted(converge.low_level_modes),
                    mode_dds.resolved_topic,
                )
        if args.replay is not None:
            device = RecordingFileSource(args.replay)
            logger.info("Replaying %d headset records from %s", len(device), args.replay)
        else:
            device = open_live_device(args.pose_host, args.pose_port, args.stale_timeout)
            logger.info("Listening for the headset pose uplink on %s:%d", args.pose_host, args.pose_port)
        device.start()

        signal.signal(signal.SIGINT, _request_stop)
        signal.signal(signal.SIGTERM, _request_stop)

        rate = RateLimiter(frequency=args.target_fps, warn=False)
        was_connected = False
        sessions = ConnectionSessions()
        last_reference_error_log = 0.0
        last_dds_error_log = 0.0
        last_preview_error_log = 0.0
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
                try:
                    delivered = retarget_dds.publish_active(active, stamp=time.time()) is not False
                except Exception as exc:
                    delivered = False
                    logger.warning("DDS active state publish failed: %s", exc)
                if delivered:
                    last_active = active
                    logger.info("VR active state %s", active)

            for event in events.update(connected, state):
                if control is not None:
                    control.request(event)
                logger.warning(
                    "controller event: %s%s", event, "" if control is not None else " (mode requests disabled)"
                )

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

            if preview_dds is not None:
                # Before the connection branch: a record with a preview and no main skeleton (headset stopped) is not
                # a skeleton connection, and nothing below runs for it.
                try:
                    preview_sample = preview.update(state)
                    if preview_sample is not None:
                        preview_dds.publish(preview_sample)
                except Exception as exc:
                    if time.time() - last_preview_error_log > 2.0:
                        logger.warning("retarget preview failed (display only, the reference is not affected): %s", exc)
                        last_preview_error_log = time.time()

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
                    # A TCP client may be attached without sending pose records yet:
                    # the headset streams poses only once its start countdown reaches Active.
                    logger.info(
                        "Waiting for fresh headset poses on port %d (no valid record within %.1fs); "
                        "nothing is published%s",
                        args.pose_port,
                        args.stale_timeout,
                        ""
                        if preview is None
                        else " to the robot (retarget preview: %d samples so far, last IK %.1f ms)"
                        % (preview.computed, 1e3 * preview.last_ik_seconds),
                    )
                    last_wait_log = time.monotonic()
                rate.sleep()
                continue

            now = time.time()
            # The headset sends at its own frame rate, below the loop rate: most ticks poll the record of the previous
            # tick again. Only a new record is retargeted, shaped and published as a reference frame (its velocities
            # are differenced on the headset clock). Hand and walking commands keep the loop rate.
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
                # A skeleton reconnection is handled the same way: the headset may have stayed Active across the loss.
                human = anchor.update(
                    build_human_data(state),
                    teleop_state=state.teleop_state,
                    resume_count=state.resume_count,
                    connected_edge=connected_edge and converge.reconnect_trigger,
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
                            # The headset leaves Resuming for Active when this equals its resume id.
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
                        controller_sample_from_vr_state(
                            state, session_id=session_id, connected=True, stamp_ns=int(now * 1e9)
                        )
                    )
                except Exception as exc:
                    if now - last_dds_error_log > 2.0:
                        logger.warning("Controller relay DDS publish failed: %s", exc)
                        last_dds_error_log = now

            if fresh and status.publish:
                try:
                    frame = _build_reference_frame(builder, qpos, now, status, tick, frame_session_id)
                    retarget_dds.publish(frame, active=active, stamp=now)
                except Exception as exc:
                    if now - last_reference_error_log > 2.0:
                        logger.warning("DDS reference frame failed: %s", exc)
                        last_reference_error_log = now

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
                        hands_text = (
                            f", hands L:{left_source} R:{right_source} q_right={np.round(hand_values[:6], 2).tolist()}"
                        )
                        if hand_dds is not None:
                            hands_text += f", HandCmd written {hand_dds.published} (rejected {hand_dds.rejected})"
                    if walk_dds is not None:
                        hands_text += (
                            f", cmd_vel vx={walk_command.vx:.2f} vy={walk_command.vy:.2f} yaw={walk_command.yaw_rate:.2f} "
                            f"written {walk_dds.published} (rejected {walk_dds.rejected})"
                        )
                    if retarget_dds is not None:
                        hands_text += (
                            f", RetargetDDS written {retarget_dds.published} (rejected {retarget_dds.rejected})"
                        )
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
                        converge_text = "WAITING for LowState (reference %s)" % (
                            "held" if status.publish else "not published"
                        )
                    elif status.converging:
                        converge_text = "ACTIVE (blend %.0f%%, residual %.3f rad)" % (
                            100 * status.progress,
                            status.residual,
                        )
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
                        "solve %.1f Hz (loop %.1f Hz), IK %.1f ms avg, DDS retarget %d, neck %s%s%s%s%s",
                        window_count / elapsed,
                        window_ticks / elapsed,
                        1e3 * window_ik_seconds / max(1, window_count),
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
        # relay -> DDS channel -> viewer (last: it waits for the render thread).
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
        if preview_dds is not None:
            preview_dds.close()
        if lowstate_dds is not None:
            lowstate_dds.close()
        if mode_dds is not None:
            mode_dds.close()
        if channel is not None:
            channel.release()
        if viewer is not None:
            viewer.close()
    return 0


__all__ = ["DEFAULT_ROBOT", "main", "parse_args"]
