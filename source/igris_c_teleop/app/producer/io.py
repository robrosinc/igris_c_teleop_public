"""ProducerIO: every endpoint of the producer, opened in one fixed order and closed in another.

Open: viewer (unless --no_viewer) -> DDS channel -> reference publisher (inactive state first) -> preview publisher ->
service client (before any other reader) -> hand / walk publishers -> RefState -> controller relay and feedback
publishers -> LowState / RobotState / PduState readers -> control items -> headset input (with the control plane).

Close: headset input -> service worker -> LowState / RobotState / PduState readers -> hand publisher -> walk stop + publisher ->
reference publisher (inactive state last) -> RefState, controller relay, feedback and preview publishers -> DDS
channel -> viewer (last: it waits for the render thread). The readers go before any publisher: an SDK publisher's
stop() keeps the GIL while CycloneDDS deletes the writer, and a reader callback waiting for the GIL at that moment
blocks the delete for good.

An endpoint that is off stays None. :meth:`ProducerIO.close` closes whatever :meth:`ProducerIO.open` got to, so it is
called even when opening failed part way.
"""

from __future__ import annotations

import argparse
import logging
import time

from ...control.registry import ControlRegistry
from ...link.network.uplink_control import UplinkControl
from ...retarget.hands import MOTOR_IDS
from ...robot.commands import command_states_from_sdk, robot_command_entries
from ...robot.dds.channel import DdsChannel
from ...robot.dds.cmd_vel import CmdVelDdsPublisher
from ...robot.dds.control_mode import ControlModeClient
from ...robot.dds.hand_cmd import HandCmdDdsPublisher
from ...robot.dds.ref_state import RefStateDdsPublisher
from ...robot.dds.retarget_frame import RetargetFrameDdsPublisher
from ...robot.dds.state_readers import LowStateSubscriber, PduStateSubscriber, RobotModeSubscriber
from ...robot.dds.teleop_signals import ControllerStatePublisher, MotionFeedbackPublisher, RetargetPreviewPublisher
from ...robot.modes import low_level_modes_from_sdk
from ...robot.status import names_from_sdk, robot_status_entries
from ...uplink.headset_source import RecordingFileSource, open_live_device
from ...uplink.walk import WALK_STOP
from ..targets import is_simulator
from ..viewer import ReferenceViewer
from .settings import teleop_setting_entries
from .stages import ProducerStages

logger = logging.getLogger("igris_c_teleop")


def _off_reason(output: str, reference_only: bool, off: bool, option: str, *, plural: bool = False) -> str:
    """Why ``output`` is off in this run, or "" when it is on."""

    verb = "are" if plural else "is"
    if reference_only:
        return f"{output} {verb} off on the PC (--reference_only)"
    if off:
        return f"{output} {verb} off on the PC ({option})"
    return ""


def _requests_text(control: ControlModeClient | None, buttons: bool, menu: bool) -> str:
    """Where the robot service requests come from, for the DDS start-up warning."""

    if control is None:
        return "; control-mode requests disabled (--no_mode_events)"
    sources = "right B=low-level, right stick=hold, left stick=HOME" if buttons else "no buttons: --no_mode_events"
    text = f"; control-mode requests on {control.request_topic} ({sources})"
    if menu:
        text += "; robot commands from the headset menu (--no_robot_commands disables)"
    return text


class ProducerIO:
    """The producer's endpoints: viewer, DDS channel, publishers, readers and the headset input."""

    def __init__(self, args: argparse.Namespace) -> None:
        self._args = args
        self.viewer: ReferenceViewer | None = None
        self.channel: DdsChannel | None = None
        self.control: ControlModeClient | None = None
        self.hand_dds: HandCmdDdsPublisher | None = None
        self.walk_dds: CmdVelDdsPublisher | None = None
        self.retarget_dds: RetargetFrameDdsPublisher | None = None
        self.ref_dds: RefStateDdsPublisher | None = None
        self.controller_dds: ControllerStatePublisher | None = None
        self.feedback_dds: MotionFeedbackPublisher | None = None
        self.preview_dds: RetargetPreviewPublisher | None = None
        self.lowstate_dds: LowStateSubscriber | None = None
        self.mode_dds: RobotModeSubscriber | None = None
        self.pdu_dds: PduStateSubscriber | None = None
        # Control plane (vr_link 3.2 on the uplink connection): the items and the 9102 side, or None when off.
        self.control_items: ControlRegistry | None = None
        self.control_link: UplinkControl | None = None
        self.device = None

    def open(self, stages: ProducerStages) -> None:
        """Open every endpoint the options ask for, in the order of the module docstring, and start the input."""

        args = self._args
        if not args.no_viewer:
            # First: with an unreachable display MuJoCo ends the process here, before anything is on the wire.
            self.viewer = ReferenceViewer.open(stages.retarget.gmr, args.robot, fps=args.viewer_fps)
            if self.viewer is None:
                logger.warning("Viewer off: this host has no display (DISPLAY / WAYLAND_DISPLAY not set).")
            else:
                logger.info(
                    "Viewer on (%.0f Hz, display only; --no_viewer disables): reference pose + GMR IK targets. Keep the "
                    "window open during a session; closing it stalls this loop once for tens of ms.",
                    args.viewer_fps,
                )
        try:
            self.channel = DdsChannel.create(
                domain_id=args.dds_domain_id,
                namespace=args.dds_namespace,
                topic_naming=args.dds_topic_naming,
                interface=args.dds_interface or "",
            )
        except ValueError as exc:
            raise SystemExit(f"--dds_*: {exc}") from exc
        except (ImportError, RuntimeError) as exc:  # no SDK, or the factory did not initialize
            raise SystemExit(str(exc)) from exc
        channel = self.channel
        self.retarget_dds = RetargetFrameDdsPublisher(channel, args.retarget_dds_topic, version=args.retarget_dds_version)
        self.retarget_dds.publish_active(False, stamp=time.time())
        logger.info("Motion reference v%d on %s", args.retarget_dds_version, self.retarget_dds.resolved_topic)
        if stages.preview is not None:
            self.preview_dds = RetargetPreviewPublisher(channel.sdk, args.preview_dds_topic)
            logger.info(
                "Retarget preview (31 joints + base, Joy_ type, display only; --no_preview disables) on %s, at most "
                "%.0f Hz, only while the headset sends a preview skeleton outside Resuming / Active",
                channel.resolve(args.preview_dds_topic),
                stages.preview.retarget_preview.fps,
            )

        if not args.reference_only:
            menu_commands = stages.control is not None and not args.no_robot_commands
            if stages.modes.events.enabled or menu_commands:
                # The simulator reset request is enabled for simulator targets only: nothing else answers it.
                self.control = ControlModeClient(
                    channel,
                    timeout_ms=args.control_mode_timeout_ms,
                    sim_reset=is_simulator(args.target),
                    hand_init_timeout_ms=args.hand_init_timeout_ms,
                )
            self.hand_dds = HandCmdDdsPublisher(channel, args.hand_dds_topic)
            logger.warning(
                "DDS ENABLED (domain %d, namespace %r, naming %s): HandCmd on %s at %.0f Hz (motor ids %s)%s. "
                "These are actuator/control-mode commands; ROBROS hardware approval is required. "
                "Nothing is published while the skeleton stream is lost.",
                args.dds_domain_id,
                args.dds_namespace,
                args.dds_topic_naming,
                self.hand_dds.resolved_topic,
                args.target_fps,
                list(MOTOR_IDS),
                _requests_text(self.control, stages.modes.events.enabled, menu_commands),
            )
            if not args.no_walk_dds:
                self.walk_dds = CmdVelDdsPublisher(channel, args.cmd_vel_dds_topic)
                walk = stages.walk
                logger.warning(
                    "cmd_vel on %s at %.0f Hz %s, then %d stop samples (left stick vx/vy<=%.2f m/s; right stick "
                    "yaw<=%.2f rad/s; deadzone %.2f; gamepad layout): walks the robot in its walk mode.",
                    self.walk_dds.resolved_topic,
                    args.target_fps,
                    "while Active, zeros included (--walk_stream_idle)"
                    if walk.stream.stream_idle
                    else "while a stick is deflected and the headset Active, silent when idle",
                    walk.stream.stop_samples,
                    walk.walk.max_linear,
                    walk.walk.max_yaw_rate,
                    walk.walk.deadzone,
                )
            if args.ref_dds_topic:
                self.ref_dds = RefStateDdsPublisher(channel, args.ref_dds_topic)
                logger.info(
                    "RefState (31 retargeted joints, MasterArmState type, display only) on %s at %.0f Hz",
                    self.ref_dds.resolved_topic,
                    args.target_fps,
                )
            if not args.no_controller_dds:
                self.controller_dds = ControllerStatePublisher(channel.sdk, args.controller_dds_topic)
                logger.info(
                    "Controller relay (headset recording toggle + buttons, Joy_ type, recorder input only) on %s at %.0f Hz",
                    channel.resolve(args.controller_dds_topic),
                    args.target_fps,
                )
            if not args.no_motion_feedback_dds:
                self.feedback_dds = MotionFeedbackPublisher(channel.sdk, args.motion_feedback_dds_topic)
                logger.info(
                    "Motion feedback (converging, arm hold; Joy_ type, HUD input only) on %s at %.0f Hz",
                    channel.resolve(args.motion_feedback_dds_topic),
                    args.target_fps,
                )
            converge = stages.shaping.converge
            if converge.enabled:
                converge.low_level_modes = low_level_modes_from_sdk(channel.sdk)
                self.lowstate_dds = LowStateSubscriber(channel, args.lowstate_dds_topic)
                self.mode_dds = RobotModeSubscriber(channel, args.robotstate_dds_topic)
                logger.info(
                    "Convergence ramp triggers: headset teleop_state RESUMING, robot modes %s on %s",
                    sorted(converge.low_level_modes),
                    self.mode_dds.resolved_topic,
                )
        if stages.control is not None:
            # Display only: the robot status rows read robotstate (shared with the ramp) and pdustate.
            if self.mode_dds is None:
                self.mode_dds = RobotModeSubscriber(channel, args.robotstate_dds_topic, purpose="robot status")
            self.pdu_dds = PduStateSubscriber(channel, args.pdustate_dds_topic)
            readouts = robot_status_entries(
                self.mode_dds.latest_status, self.pdu_dds.latest, names_from_sdk(channel.sdk)
            )
            # The teleop values: session-only, changed only while the headset is Stopped or Paused.
            settings = teleop_setting_entries(
                stages.walk.walk,
                stages.shaping.converge,
                walk_off=_off_reason("cmd_vel", args.reference_only, args.no_walk_dds, "--no_walk_dds"),
                converge_off=_off_reason(
                    "the convergence ramp", args.reference_only, args.no_converge, "--no_converge"
                ),
            )
            # Robot commands: DRAFT texts and rules, for the robot team to confirm before real-robot use.
            commands = robot_command_entries(
                self.control,
                self.mode_dds.latest_status,
                command_states_from_sdk(channel.sdk),
                simulator=is_simulator(args.target),
                off=_off_reason(
                    "robot commands", args.reference_only, args.no_robot_commands, "--no_robot_commands", plural=True
                ),
                mode_requests_off="control-mode requests are off on the PC (--no_mode_events)"
                if args.no_mode_events
                else "",
            )
            self.control_items = ControlRegistry([*readouts, *commands, *settings])
            self.control_link = UplinkControl()
            logger.info(
                "Control plane (vr_link 3.2) on the uplink connection for 3.2 headsets: %d robot readouts, "
                "%d robot commands (%s), %d teleop values (%s) (--no_control disables); an older headset gets "
                "nothing on it",
                len(readouts),
                len(commands),
                ", ".join(
                    entry.item.label if not entry.unavailable else f"{entry.item.label} off" for entry in commands
                ),
                len(settings),
                ", ".join(
                    f"{entry.item.label} {entry.state().text}" if not entry.unavailable else f"{entry.item.label} off"
                    for entry in settings
                ),
            )
            if any(not entry.unavailable for entry in commands):
                logger.warning(
                    "Robot commands on the control plane are DRAFTS (texts, caution, state rules): the robot team "
                    "confirms them before real-robot use. --no_robot_commands turns them off."
                )
        if args.replay is not None:
            self.device = RecordingFileSource(args.replay)
            logger.info("Replaying %d headset records from %s", len(self.device), args.replay)
        else:
            self.device = open_live_device(
                args.pose_host, args.pose_port, args.stale_timeout, control=self.control_link
            )
            logger.info("Listening for the headset pose uplink on %s:%d", args.pose_host, args.pose_port)
        self.device.start()

    def close(self, stages: ProducerStages) -> None:
        """Close in the order of the module docstring; the walk stage's owed stop samples go out before its publisher."""

        if self.device is not None:
            self.device.close()
        stages.modes.events.enabled = False
        if self.control is not None:
            self.control.close()
        # Readers first: no state callback may be waiting for the GIL while a publisher's stop() holds it.
        if self.lowstate_dds is not None:
            self.lowstate_dds.close()
        if self.mode_dds is not None:
            self.mode_dds.close()
        if self.pdu_dds is not None:
            self.pdu_dds.close()
        if self.hand_dds is not None:
            self.hand_dds.close()
        if self.walk_dds is not None:
            # Rest of the stop burst, back to back (all of it when a stick was still deflected).
            for _ in range(stages.walk.stream.stops_owed):
                try:
                    self.walk_dds.publish(WALK_STOP, time.time())
                except Exception as exc:
                    logger.warning("cmd_vel stop publish failed: %s", exc)
                    break
            self.walk_dds.close()
        if self.retarget_dds is not None:
            try:
                self.retarget_dds.publish_active(False, stamp=time.time())
            except Exception as exc:
                logger.warning("DDS active state shutdown publish failed: %s", exc)
            self.retarget_dds.close()
        if self.ref_dds is not None:
            self.ref_dds.close()
        if self.controller_dds is not None:
            self.controller_dds.close()
        if self.feedback_dds is not None:
            self.feedback_dds.close()
        if self.preview_dds is not None:
            self.preview_dds.close()
        if self.channel is not None:
            self.channel.release()
        if self.viewer is not None:
            self.viewer.close()


__all__ = ["ProducerIO"]
