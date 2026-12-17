"""The producer's stages: what one loop tick does with a headset record, in the order the loop calls them.

  HeadsetInput   the record -> skeleton connection, session id, Active (and its active-state message), new record
  ModeRequests   controller buttons -> control-mode requests
  WalkCommand    thumbsticks -> cmd_vel (a stop burst on release, pause, skeleton loss and exit)
  PreviewStage   the preview skeleton -> retarget preview (display only, outside Resuming / Active)
  ControlStage   control-plane requests -> results, item status -> the 9102 connection (control.stage)
  Retarget       a new record -> robot pose (resume anchor, GMR, neck); every tick -> hand command and hand sources
  Shaping        the pose -> arm hold -> convergence ramp; the hand command -> its ramp
  Outputs        motion feedback, HandCmd, RefState, controller relay, reference frame, viewer

A stage holds its processing objects and its state between ticks, and opens nothing: the endpoints it writes to or
reads from are opened and closed by :class:`.io.ProducerIO` and handed to it on each call (None when that output is
off). The tunable values come from :class:`.params.TeleopParams`.
"""

from __future__ import annotations

import argparse
import logging
import time
import uuid
from dataclasses import dataclass
from typing import Any

import numpy as np

from ...control.stage import ControlStage
from ...link.messages.teleop_dds import MotionFeedbackSample, controller_sample_from_vr_state
from ...link.types import TeleopState, VRInputState
from ...retarget.gmr.hand_retarget.igris_c_hand_command import HandSourceArbiter
from ...retarget.hands import HandTargets
from ...retarget.neck import NeckOverride, head_relative_neck_angles
from ...retarget.preview import RetargetPreview
from ...retarget.retarget_frame import FREE_JOINT_QPOS_SIZE, RetargetFramePayloadBuilder
from ...shaping.anchor import OperatorFrameAnchor
from ...shaping.arm_hold import SIDES, ArmHold
from ...shaping.converge import ConvergeGate, ConvergeStatus, converge_qpos_indices
from ...uplink.controller import ConnectionSessions, ControllerEvents
from ...uplink.headset_source import build_human_data, skeleton_complete
from ...uplink.source_timing import SourceTick, SourceTimeline
from ...uplink.walk import WALK_STOP, ThumbstickWalk, WalkStream
from .params import RetargetParams, TeleopParams, WalkParams

logger = logging.getLogger("igris_c_teleop")


class LogThrottle:
    """Lets a repeated warning through at most once per period (wall-clock seconds)."""

    def __init__(self, period_s: float = 2.0) -> None:
        self.period_s = period_s
        self.last = 0.0

    def due(self, now: float) -> bool:
        return now - self.last > self.period_s

    def mark(self, now: float) -> None:
        self.last = now


@dataclass(frozen=True)
class InputTick:
    """One loop tick's headset record and what it says about the connection."""

    state: VRInputState
    connected: bool
    """A complete skeleton arrived within the stale timeout (``skeleton_complete``)."""
    connected_edge: bool
    """First connected tick after a loss or the start."""
    session_id: int
    """Skeleton connection count, for the controller relay."""
    active: bool
    """Connected and the headset Active; carried by every reference frame."""


class HeadsetInput:
    """The headset's records: skeleton connection, session id, Active state, and the reference timing."""

    def __init__(self, *, source_timing: bool) -> None:
        # Reference timing: one frame per new headset record, on the headset clock (uplink/source_timing.py).
        self.timeline = SourceTimeline(enabled=source_timing)
        self._sessions = ConnectionSessions()
        self._was_connected = False
        self._last_teleop_state = None
        self._last_active = False

    def update(self, state: VRInputState) -> InputTick:
        connected = skeleton_complete(state)
        session_id = self._sessions.update(connected)
        connected_edge = connected and not self._was_connected
        if connected != self._was_connected:
            logger.info("VR skeleton %s", "connected" if connected else "lost; publishing stopped, consumers hold")
            self._was_connected = connected
        if connected and state.teleop_state != self._last_teleop_state:
            logger.info("headset teleop_state %s", state.teleop_state.name)
            self._last_teleop_state = state.teleop_state
        active = connected and state.teleop_state == TeleopState.ACTIVE
        return InputTick(state, connected, connected_edge, session_id, active)

    def publish_active(self, tick: InputTick, publisher: Any) -> None:
        """The reference topic's active-state message on an Active edge, retried every tick until it is delivered."""

        if tick.active == self._last_active:
            return
        try:
            delivered = publisher.publish_active(tick.active, stamp=time.time()) is not False
        except Exception as exc:
            delivered = False
            logger.warning("DDS active state publish failed: %s", exc)
        if delivered:
            self._last_active = tick.active
            logger.info("VR active state %s", tick.active)

    def source_tick(self, tick: InputTick) -> SourceTick:
        """Whether the record is new, on the headset clock. Connected ticks only."""

        source = self.timeline.update(getattr(tick.state, "source_timestamp_ns", 0))
        if tick.connected_edge:
            logger.info(
                "reference timing: %s",
                "one frame per headset record, velocities on the headset clock"
                if source.source_ns is not None
                else "every loop tick on the host clock (%s)"
                % ("--no_source_timing" if not self.timeline.enabled else "the sender provides no timestamp_ns"),
            )
        return source

    def reset(self) -> None:
        """Skeleton lost."""

        self.timeline.reset()
        self._last_teleop_state = None


class ModeRequests:
    """Controller button edges -> control-mode requests (right B low-level control, right stick hold, left stick
    HOME; what each requests is ``robot.modes.EVENT_TO_CONTROL_MODE``)."""

    def __init__(self, *, enabled: bool) -> None:
        self.events = ControllerEvents(enabled=enabled)

    def step(self, tick: InputTick, control: Any) -> None:
        for event in self.events.update(tick.connected, tick.state):
            if control is not None:
                control.request(event)
            logger.warning("controller event: %s%s", event, "" if control is not None else " (mode requests disabled)")


class WalkCommand:
    """Thumbsticks -> cmd_vel while Active.

    Streams only while a stick is deflected, then a stop burst (release, pause, skeleton lost): the robot has one walk
    buffer for every source, so idle zeros would override the phone app.
    """

    def __init__(self, params: WalkParams, *, errors: LogThrottle) -> None:
        self.walk = ThumbstickWalk(
            max_linear=params.max_linear_m_s,
            max_yaw_rate=params.max_yaw_rate_rad_s,
            deadzone=params.deadzone,
            invert_lateral=params.invert_lateral,
            invert_yaw=params.invert_yaw,
        )
        self.stream = WalkStream(stream_idle=params.stream_idle)
        self.command = WALK_STOP
        self._errors = errors

    def step(self, tick: InputTick, publisher: Any) -> None:
        if publisher is None:
            return
        self.command = self.walk.command(tick.state, tick.active) if tick.connected else WALK_STOP
        sample = self.stream.step(self.command, tick.active)
        if sample is not None:
            try:
                publisher.publish(sample, time.time())
            except Exception as exc:
                if self._errors.due(time.time()):
                    logger.warning("cmd_vel DDS publish failed: %s", exc)
                    self._errors.mark(time.time())


class PreviewStage:
    """The headset's preview skeleton -> retarget preview, on a retargeting instance of its own.

    Display only: the pose the live skeleton would give while stopped / paused. The own instance keeps the reference
    path's IK warm start untouched (retarget/preview.py).
    """

    def __init__(self, robot: str, params: RetargetParams, *, fps: float) -> None:
        self.retarget_preview = RetargetPreview(
            robot,
            actual_human_height=params.human_height_m,
            fps=fps,
            yaw_sign=params.neck_yaw_sign,
            pitch_sign=params.neck_pitch_sign,
        )
        self._errors = LogThrottle()

    def step(self, state: VRInputState, publisher: Any) -> None:
        # Before the connection branch: a record with a preview and no main skeleton (headset stopped) is not a
        # skeleton connection, and nothing after it runs for that record.
        if publisher is None:
            return
        try:
            sample = self.retarget_preview.update(state)
            if sample is not None:
                publisher.publish(sample)
        except Exception as exc:
            if self._errors.due(time.time()):
                logger.warning("retarget preview failed (display only, the reference is not affected): %s", exc)
                self._errors.mark(time.time())


class Retarget:
    """Operator skeleton -> robot pose (resume anchor, GMR, neck override); hand command and per-hand source."""

    def __init__(self, robot: str, params: RetargetParams, *, resume_anchor: bool) -> None:
        from ...retarget.gmr import GeneralMotionRetargeting

        self.gmr = GeneralMotionRetargeting(
            src_human="vr",
            tgt_robot=robot,
            actual_human_height=params.human_height_m,
            verbose=False,
        )
        self.neck = NeckOverride(self.gmr.model, yaw_sign=params.neck_yaw_sign, pitch_sign=params.neck_pitch_sign)
        self.hands = HandTargets(params.finger_source)
        # Arm hold needs a per-hand source decision even when the finger command is off.
        self.hold_arbiter = HandSourceArbiter(None) if not self.hands.enabled else None
        self.anchor = OperatorFrameAnchor(enabled=resume_anchor)
        self.neck_yaw_pitch: tuple[float, float] | None = None
        self.last_ik_seconds = 0.0

    def hand_command(self, state: VRInputState) -> tuple[np.ndarray | None, dict[str, str]]:
        """Finger command (None with no output yet or ``--finger_source none``) and each hand's source."""

        values = self.hands.update(state)
        if self.hands.enabled:
            sources = dict(zip(SIDES, self.hands.active_sources))
        else:
            sources = {
                "left": self.hold_arbiter.decide("left", state.left_hand, state.left_input),
                "right": self.hold_arbiter.decide("right", state.right_hand, state.right_input),
            }
        return values, sources

    def pose(self, state: VRInputState, *, reanchor: bool) -> np.ndarray:
        """The robot pose (qpos) of a new record, neck override applied."""

        started = time.perf_counter()
        # A Start/Resume keeps the operator's heading and position where the last retargeted skeleton had them
        # (one rigid horizontal transform, re-fixed on the resume edge), so the reference shows no jump for a
        # turn or a walk made while paused. Posture differences are left to the convergence ramp.
        # A skeleton reconnection is handled the same way: the headset may have stayed Active across the loss.
        human = self.anchor.update(
            build_human_data(state),
            teleop_state=state.teleop_state,
            resume_count=state.resume_count,
            connected_edge=reanchor,
        )
        qpos = self.gmr.retarget(human, offset_to_ground=True)
        self.last_ik_seconds = time.perf_counter() - started
        self.neck_yaw_pitch = self.neck.apply(qpos, head_relative_neck_angles(state))
        return qpos

    def reset(self) -> None:
        """Skeleton lost."""

        self.hands.reset()
        self.anchor.reset()
        if self.hold_arbiter is not None:
            self.hold_arbiter.reset()


class Shaping:
    """Reference shaping, in this order: arm hold (per side), then the convergence ramp; and the hand command's ramp."""

    def __init__(self, params: TeleopParams, *, model: Any, nq: int, lowstate_available: bool) -> None:
        self.arm_hold = ArmHold(
            model,
            enabled=params.arm_hold.enabled,
            release_stable_s=params.arm_hold.release_stable_s,
            release_rate=params.arm_hold.release_rate_rad_s,
        )
        converge = params.converge
        self.converge = ConvergeGate(
            np.arange(FREE_JOINT_QPOS_SIZE, nq),
            duration_s=converge.seconds,
            max_rate=converge.max_rate_rad_s,
            hand_rate=converge.hand_rate,
            lowstate_max_age_s=converge.lowstate_max_age_s,
            enabled=converge.enabled and lowstate_available,
            in_step=converge.in_step,
            model=model if converge.ramp_root else None,
            ramp_indices=converge_qpos_indices(model, converge.joints),
            reconnect_trigger=converge.reconnect_trigger,
        )
        # Results of the last retargeted record. A tick that polls the same record again re-uses them for the
        # outputs; status None forces a retarget (first tick after a (re)connection).
        self.status: ConvergeStatus | None = None
        self.holding: tuple[bool, bool] = (False, False)

    def shape_pose(
        self,
        qpos: np.ndarray,
        *,
        state: VRInputState,
        now: float,
        connected_edge: bool,
        hand_sources: dict[str, str],
        mode_reader: Any,
        lowstate_reader: Any,
    ) -> ConvergeStatus:
        """Shape a new record's pose in place; the readers give the robot mode and measured joints (or are None)."""

        self.holding = self.arm_hold.update(
            qpos,
            now=now,
            requests={side: ArmHold.hold_requested(state, side, hand_sources[side]) for side in SIDES},
        )
        mode_sample = mode_reader.latest() if mode_reader is not None else None
        self.status = self.converge.update(
            qpos,
            now=now,
            teleop_state=state.teleop_state,
            connected_edge=connected_edge,
            robot_mode=mode_sample[0] if mode_sample is not None else None,
            lowstate=lowstate_reader.latest() if lowstate_reader is not None else None,
            resume_count=state.resume_count,
        )
        return self.status

    def shape_hand(self, values: np.ndarray | None, now: float) -> np.ndarray | None:
        # While a trigger waits for a fresh LowState, qpos is the held reference and the hand command the held one
        # (None, like the frame, when there is no earlier output to hold).
        return self.converge.shape_hand(values, now)

    def reset(self) -> None:
        """Skeleton lost."""

        self.arm_hold.reset()
        self.converge.reset()
        self.status = None


class Outputs:
    """Writes one connected tick: motion feedback, HandCmd, RefState, controller relay, reference frame, viewer (in
    this order)."""

    def __init__(
        self,
        model: Any,
        *,
        robot: str,
        target_fps: float,
        velocity_lpf_hz: float | None,
        zero_velocity_frames: int,
        session_id: str | None,
        errors: LogThrottle,
    ) -> None:
        self.builder = RetargetFramePayloadBuilder(
            model,
            robot_name=robot,
            target_fps=target_fps,
            velocity_lpf_hz=velocity_lpf_hz,
            zero_velocity_frames=zero_velocity_frames,
            session_id=session_id,
        )
        self.session_id = session_id
        """record_meta.session_id of this run (None without source timing)."""
        self._errors = errors
        self._reference_errors = LogThrottle()

    def publish(
        self,
        io: Any,
        *,
        tick: InputTick,
        now: float,
        fresh: bool,
        source: SourceTick,
        qpos: np.ndarray,
        status: ConvergeStatus,
        holding: tuple[bool, bool],
        hand_values: np.ndarray | None,
        gmr: Any,
    ) -> None:
        """``io`` is the :class:`.io.ProducerIO`; an endpoint that is None is skipped."""

        if io.feedback_dds is not None:
            try:
                io.feedback_dds.publish(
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
                if self._errors.due(now):
                    logger.warning("Motion feedback DDS publish failed: %s", exc)
                    self._errors.mark(now)
        if io.hand_dds is not None and hand_values is not None:
            try:
                io.hand_dds.publish(hand_values)
            except Exception as exc:
                if self._errors.due(now):
                    logger.warning("HandCmd DDS publish failed: %s", exc)
                    self._errors.mark(now)
        if fresh and io.ref_dds is not None and status.publish:
            # After the neck override so the headset's FK sees the same neck the policy is told.
            try:
                io.ref_dds.publish(qpos[FREE_JOINT_QPOS_SIZE:], now)
            except Exception as exc:
                if self._errors.due(now):
                    logger.warning("RefState DDS publish failed: %s", exc)
                    self._errors.mark(now)
        if io.controller_dds is not None:
            # Same wall-clock sample as the RefState stamp; only while connected, like every other output.
            try:
                io.controller_dds.publish(
                    controller_sample_from_vr_state(
                        tick.state, session_id=tick.session_id, connected=True, stamp_ns=int(now * 1e9)
                    )
                )
            except Exception as exc:
                if self._errors.due(now):
                    logger.warning("Controller relay DDS publish failed: %s", exc)
                    self._errors.mark(now)

        if fresh and status.publish:
            try:
                frame = self._reference_frame(qpos, now, status, source)
                io.retarget_dds.publish(frame, active=tick.active, stamp=now)
            except Exception as exc:
                if self._reference_errors.due(now):
                    logger.warning("DDS reference frame failed: %s", exc)
                    self._reference_errors.mark(now)

        if fresh and io.viewer is not None:
            # After every output of the tick. Decimated, never raises; turns itself off on a closed window.
            io.viewer.update(qpos, gmr.scaled_human_data)

    def _reference_frame(self, qpos: np.ndarray, now: float, status: ConvergeStatus, source: SourceTick) -> dict:
        # A ramp starts at measured joints, potentially jumping from the previous
        # reference. Do not differentiate across that replacement. Reset only on
        # the start edge so velocity feedback resumes while the ramp continues.
        if status.trigger is not None:
            self.builder.reset()
        if source is None or source.source_ns is None:
            return self.builder.build(qpos, now)
        # One source_session_id per continuous headset clock: the consumer restarts its history when it changes.
        return self.builder.build(
            qpos,
            now,
            source_timestamp_ns=source.source_ns,
            source_session_id=f"{self.session_id}:{source.segment}",
        )

    def reset(self) -> None:
        """Skeleton lost."""

        self.builder.reset()


@dataclass
class ProducerStages:
    """The stages of one producer run; ``preview`` / ``control`` are None when the retarget preview / the control
    plane is off."""

    headset: HeadsetInput
    modes: ModeRequests
    walk: WalkCommand
    preview: PreviewStage | None
    retarget: Retarget
    shaping: Shaping
    outputs: Outputs
    control: ControlStage | None = None


def build_stages(args: argparse.Namespace, params: TeleopParams, *, preview_enabled: bool) -> ProducerStages:
    """Build every stage (GMR loads here) and log the configuration. Opens no endpoint."""

    retarget = Retarget(args.robot, params.retarget, resume_anchor=params.converge.resume_anchor)
    headset = HeadsetInput(source_timing=not args.no_source_timing)
    # One warning timer shared by cmd_vel, motion feedback, HandCmd, RefState and controller relay failures.
    output_errors = LogThrottle()
    outputs = Outputs(
        retarget.gmr.model,
        robot=args.robot,
        target_fps=args.target_fps,
        velocity_lpf_hz=args.velocity_lpf_hz if args.velocity_lpf_hz > 0.0 else None,
        zero_velocity_frames=args.zero_velocity_frames,
        session_id=uuid.uuid4().hex if headset.timeline.enabled else None,
        errors=output_errors,
    )
    preview = PreviewStage(args.robot, params.retarget, fps=args.preview_fps) if preview_enabled else None
    modes = ModeRequests(enabled=not args.no_mode_events)
    try:
        walk = WalkCommand(params.walk, errors=output_errors)
    except ValueError as exc:
        raise SystemExit(f"--walk_*: {exc}") from exc
    shaping = Shaping(
        params, model=retarget.gmr.model, nq=outputs.builder.nq, lowstate_available=not args.reference_only
    )
    # A recording replay has no headset to answer.
    control = ControlStage() if not args.no_control and args.replay is None else None
    stages = ProducerStages(headset, modes, walk, preview, retarget, shaping, outputs, control)
    _log_configuration(args, params, stages)
    return stages


def _log_configuration(args: argparse.Namespace, params: TeleopParams, stages: ProducerStages) -> None:
    builder, neck = stages.outputs.builder, stages.retarget.neck
    converge, arm_hold = stages.shaping.converge, stages.shaping.arm_hold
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
        stages.retarget.hands.source,
        "on" if arm_hold.enabled else "off",
        params.arm_hold.release_stable_s,
        params.arm_hold.release_rate_rad_s,
        "on"
        if converge.enabled
        else ("off (--no_converge)" if not params.converge.enabled else "off (needs DDS LowState; --reference_only)"),
        params.converge.joints,
        converge.ramp_indices.size,
        converge.hinge_indices.size,
        params.converge.seconds,
        params.converge.max_rate_rad_s,
        params.converge.hand_rate,
        params.converge.lowstate_max_age_s,
        "in step" if params.converge.in_step else "per joint (--converge_per_joint)",
        "feet-anchored" if converge.root_follows_ramp else "live",
        "on" if stages.retarget.anchor.enabled else "off (--no_resume_anchor)",
        "handled like a resume" if converge.reconnect_trigger else "not handled (--no_reconnect_converge)",
    )


__all__ = [
    "HeadsetInput",
    "InputTick",
    "LogThrottle",
    "ModeRequests",
    "Outputs",
    "PreviewStage",
    "ProducerStages",
    "Retarget",
    "Shaping",
    "WalkCommand",
    "build_stages",
]
