"""ProducerIO: every endpoint of the producer, opened in one fixed order and closed in another.

Open: viewer (unless --no_viewer) -> DDS channel -> reference publisher (inactive state first) -> preview publisher ->
service client (before any other reader) -> hand / walk publishers -> RefState -> controller relay and feedback
publishers -> LowState / RobotState readers -> headset input.

Close: headset input -> service worker -> LowState / RobotState readers -> hand publisher -> walk stop + publisher ->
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

from ...retarget.hands import MOTOR_IDS
from ...robot.dds.channel import DdsChannel
from ...robot.dds.cmd_vel import CmdVelDdsPublisher
from ...robot.dds.control_mode import ControlModeClient
from ...robot.dds.hand_cmd import HandCmdDdsPublisher
from ...robot.dds.ref_state import RefStateDdsPublisher
from ...robot.dds.retarget_frame import RetargetFrameDdsPublisher
from ...robot.dds.state_readers import LowStateSubscriber, RobotModeSubscriber
from ...robot.dds.teleop_signals import ControllerStatePublisher, MotionFeedbackPublisher, RetargetPreviewPublisher
from ...robot.modes import low_level_modes_from_sdk
from ...uplink.headset_source import RecordingFileSource, open_live_device
from ...uplink.walk import WALK_STOP
from ..targets import is_simulator
from ..viewer import ReferenceViewer
from .stages import ProducerStages

logger = logging.getLogger("igris_c_teleop")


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
            if stages.modes.events.enabled:
                # The simulator reset request is enabled for simulator targets only: nothing else answers it.
                self.control = ControlModeClient(
                    channel, timeout_ms=args.control_mode_timeout_ms, sim_reset=is_simulator(args.target)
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
                f"; control-mode requests on {self.control.request_topic} (right B=low-level, right stick=hold, left stick=HOME)"
                if self.control is not None
                else "; control-mode requests disabled (--no_mode_events)",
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
        if args.replay is not None:
            self.device = RecordingFileSource(args.replay)
            logger.info("Replaying %d headset records from %s", len(self.device), args.replay)
        else:
            self.device = open_live_device(args.pose_host, args.pose_port, args.stale_timeout)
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
