"""Command line of the producer (``igris-c-gmr``): its options and the checks made before anything starts.

The options, help texts, defaults and error messages are the producer's interface: the launcher forwards the options
it does not know to the producer. ``DESCRIPTION`` is the ``--help`` text.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ...link.messages.teleop_dds import CONTROLLER_TOPIC as DEFAULT_CONTROLLER_TOPIC
from ...link.messages.teleop_dds import MOTION_FEEDBACK_TOPIC as DEFAULT_MOTION_FEEDBACK_TOPIC
from ...link.messages.teleop_dds import RETARGET_PREVIEW_TOPIC as DEFAULT_RETARGET_PREVIEW_TOPIC
from ...retarget.hands import FINGER_SOURCES
from ...retarget.preview import DEFAULT_PREVIEW_FPS
from ...robot.dds.channel import TOPIC_NAMINGS
from ...robot.dds.cmd_vel import DEFAULT_CMD_VEL_TOPIC
from ...robot.dds.hand_cmd import DEFAULT_HAND_TOPIC
from ...robot.dds.ref_state import DEFAULT_REF_TOPIC
from ...robot.dds.retarget_frame import DEFAULT_RETARGET_TOPIC
from ...robot.dds.state_readers import DEFAULT_LOWSTATE_TOPIC, DEFAULT_PDUSTATE_TOPIC, DEFAULT_ROBOTSTATE_TOPIC
from ...shaping.converge import CONVERGE_JOINT_SETS
from ...uplink.headset_source import DEFAULT_POSE_PORT
from ...uplink.walk import DEFAULT_DEADZONE, DEFAULT_MAX_LINEAR, DEFAULT_MAX_YAW_RATE
from ..targets import DEFAULT_TARGET, TARGETS
from ..viewer import DEFAULT_VIEWER_FPS

DEFAULT_ROBOT = "robros_igris_c_v2"

DESCRIPTION = """Retarget headset poses and publish the motion reference over SDK DDS.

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
  service/control_mode/request carries controller button requests and the
    headset menu's robot commands; service/hand_init/request and
    service/mujoco_sim/request carry the menu's HAND INIT and SIM RESET.
  gmr/refstate is an optional pose for the headset overlay (--ref_dds_topic).
  vr/controller relays controller state and recording toggles to recorders.
  teleop/motion_feedback sends convergence and arm-hold state to the headset
    through the stream (app/stream.py).
  teleop/retarget_preview carries the pose the headset's live preview skeleton
    would give while stopped or paused (display only, --no_preview disables).

Control plane (vr_link 3.2, on the uplink connection)
  To a headset whose Hello says 3.2 the producer sends its control items and
  their state on the uplink connection (port 9102 by default) and answers its
  requests. The items are the ROBOT STATUS readouts from robotstate and
  pdustate (display only) and the TELEOP · PC values WALK SPEED
  (--walk_max_linear), TURN RATE (--walk_max_yaw_rate) and CONVERGE RATE
  (--converge_max_rad_s): the headset menu may change them while it is
  Stopped or Paused, for this producer run only. An older headset gets
  nothing on that connection. --no_control turns it off; a --replay run has
  none.
  The robot commands HOLD, HOME, WALK, LOW, WALK LOW, HAND INIT and, for a
  simulator target, SIM RESET switch the robot's mode, start a motion or
  initialize the hands. Their texts and rules are DRAFTS for the robot team
  to confirm before real-robot use. --no_robot_commands turns them off;
  --no_mode_events turns off the control-mode ones (HOLD to WALK LOW) along
  with the buttons.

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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m igris_c_teleop", description=DESCRIPTION, formatter_class=argparse.RawDescriptionHelpFormatter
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
    vr.add_argument(
        "--no_control",
        action="store_true",
        help="No control plane (vr_link 3.2) on the uplink connection: the PC writes nothing on it, like a 3.1 PC, "
        "and a 3.2 headset shows no robot status. A --replay run has none either.",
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
        "--hand_init_timeout_ms",
        type=int,
        default=15000,
        help="Service timeout of the menu's HAND INIT (DRAFT: the igris_c bridge allows its hand-init path up to "
        "15 s).",
    )
    dds.add_argument(
        "--no_mode_events",
        action="store_true",
        help="Ignore controller buttons and refuse the menu's control-mode commands (no control-mode requests).",
    )
    dds.add_argument(
        "--no_robot_commands",
        action="store_true",
        help="No robot commands from the headset menu (the ROBOT page's buttons show as off); the controller "
        "buttons stay as they are.",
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
        "--pdustate_dds_topic",
        type=str,
        default=DEFAULT_PDUSTATE_TOPIC,
        help="Bare PduState topic (E-stop, power relays, PDU, battery: rows of the control plane).",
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
        help="Walk speed (vx, vy) at full left-stick deflection (m/s); gamepad kMaxLinear. Start value of the menu's "
        "WALK SPEED (0.25 .. 1.0 in steps of 0.05).",
    )
    walk.add_argument(
        "--walk_max_yaw_rate",
        type=float,
        default=DEFAULT_MAX_YAW_RATE,
        help="Turn rate at full right-stick deflection (rad/s); gamepad kMaxAngular. Start value of the menu's "
        "TURN RATE (0.3 .. 1.0 in steps of 0.1).",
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
        "--converge_max_rad_s",
        type=float,
        default=0.6,
        help="Per-joint rate cap while converging (0 = no cap). Start value of the menu's CONVERGE RATE (0.5 .. 1.5 in "
        "steps of 0.1); with 0 the menu cannot change it.",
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
        help="Bare RobotState topic (control mode: entry into a low-level mode starts the ramp; the ROBOT MODE row "
        "of the control plane).",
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


def check_args(args: argparse.Namespace) -> bool:
    """The start-up checks, in their fixed order; a failed check ends the process with its message.

    Returns whether the retarget preview runs.
    """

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
    return preview_enabled


__all__ = ["DEFAULT_ROBOT", "DESCRIPTION", "check_args", "parse_args"]
