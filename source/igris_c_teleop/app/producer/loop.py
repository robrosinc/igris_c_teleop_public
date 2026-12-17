"""The producer's main loop: start-up, the fixed order of one tick, and shutdown.

One tick:
  1. headset record -> connection, session, Active (HeadsetInput); the active-state message on an Active edge
  2. control-mode requests, cmd_vel, retarget preview, control plane: every tick, connected or not
  3. skeleton lost: reset every stage, publish nothing else, wait for the next tick
  4. connected: hand command and sources every tick; for a new record (or the first after a (re)connection) the pose
     (Retarget) and its shaping (Shaping); then the hand command's ramp
  5. outputs (Outputs), --measure_fps counters, sleep to the loop rate
"""

from __future__ import annotations

import argparse
import logging
import math
import signal
import time

import numpy as np

from .cli import check_args, parse_args
from .io import ProducerIO
from .params import TeleopParams
from .stages import InputTick, ProducerStages, build_stages

logger = logging.getLogger("igris_c_teleop")


class _StopRequest:
    """SIGINT / SIGTERM handler: the loop ends after the current tick."""

    def __init__(self) -> None:
        self.requested = False

    def __call__(self, signum, frame) -> None:
        self.requested = True


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=args.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    preview_enabled = check_args(args)
    params = TeleopParams.from_args(args)

    from loop_rate_limiters import RateLimiter

    stages = build_stages(args, params, preview_enabled=preview_enabled)
    io = ProducerIO(args)
    stop = _StopRequest()
    try:
        try:
            io.open(stages)
        except ImportError as exc:  # binding without a message class an endpoint needs
            raise SystemExit(str(exc)) from exc
        signal.signal(signal.SIGINT, stop)
        signal.signal(signal.SIGTERM, stop)
        rate = RateLimiter(frequency=args.target_fps, warn=False)
        _run(args, io, stages, rate, stop)
    finally:
        io.close(stages)
    return 0


def _run(args: argparse.Namespace, io: ProducerIO, stages: ProducerStages, rate, stop: _StopRequest) -> None:
    headset, retarget, shaping, outputs = stages.headset, stages.retarget, stages.shaping, stages.outputs
    measurements = _Measurements()
    last_wait_log = time.monotonic()
    qpos = None

    while not stop.requested:
        tick = headset.update(io.device.advance(0.0))
        headset.publish_active(tick, io.retarget_dds)
        stages.modes.step(tick, io.control)
        stages.walk.step(tick, io.walk_dds)
        if stages.preview is not None:
            stages.preview.step(tick.state, io.preview_dds)
        if stages.control is not None:
            stages.control.step(io.control_link, io.control_items)

        if not tick.connected:
            outputs.reset()
            retarget.reset()
            shaping.reset()
            headset.reset()
            if time.monotonic() - last_wait_log >= 5.0:
                # A TCP client may be attached without sending pose records yet:
                # the headset streams poses only once its start countdown reaches Active.
                preview = stages.preview.retarget_preview if stages.preview is not None else None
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
        source = headset.source_tick(tick)
        fresh = source.fresh or shaping.status is None

        hand_values, hand_sources = retarget.hand_command(tick.state)
        if fresh:
            qpos = retarget.pose(tick.state, reanchor=tick.connected_edge and shaping.converge.reconnect_trigger)
            measurements.solved(retarget.last_ik_seconds)
            shaping.shape_pose(
                qpos,
                state=tick.state,
                now=now,
                connected_edge=tick.connected_edge,
                hand_sources=hand_sources,
                mode_reader=io.mode_dds,
                lowstate_reader=io.lowstate_dds,
            )
        hand_values = shaping.shape_hand(hand_values, now)

        outputs.publish(
            io,
            tick=tick,
            now=now,
            fresh=fresh,
            source=source,
            qpos=qpos,
            status=shaping.status,
            holding=shaping.holding,
            hand_values=hand_values,
            gmr=retarget.gmr,
        )

        measurements.ticks += 1
        if args.measure_fps:
            measurements.log_if_due(io, stages, tick, hand_values)
        rate.sleep()


class _Measurements:
    """--measure_fps: solve and loop rate, IK time and output counters, logged every 2 s."""

    def __init__(self) -> None:
        self._window_start = time.monotonic()
        self._solves = 0
        self._ik_seconds = 0.0
        self.ticks = 0
        """Connected ticks in the window."""

    def solved(self, ik_seconds: float) -> None:
        self._solves += 1
        self._ik_seconds += ik_seconds

    def log_if_due(
        self, io: ProducerIO, stages: ProducerStages, tick: InputTick, hand_values: np.ndarray | None
    ) -> None:
        elapsed = time.monotonic() - self._window_start
        if elapsed < 2.0:
            return
        state, retarget, shaping = tick.state, stages.retarget, stages.shaping
        status, converge, holding = shaping.status, shaping.converge, shaping.holding
        neck_yaw_pitch = retarget.neck_yaw_pitch
        neck_text = (
            "n/a"
            if neck_yaw_pitch is None
            else f"yaw {math.degrees(neck_yaw_pitch[0]):.1f} pitch {math.degrees(neck_yaw_pitch[1]):.1f} deg"
        )
        hands_text = ""
        if retarget.hands.enabled and hand_values is not None:
            left_source, right_source = retarget.hands.active_sources
            hands_text = f", hands L:{left_source} R:{right_source} q_right={np.round(hand_values[:6], 2).tolist()}"
            if io.hand_dds is not None:
                hands_text += f", HandCmd written {io.hand_dds.published} (rejected {io.hand_dds.rejected})"
        if io.walk_dds is not None:
            walk_command = stages.walk.command
            hands_text += (
                f", cmd_vel vx={walk_command.vx:.2f} vy={walk_command.vy:.2f} yaw={walk_command.yaw_rate:.2f} "
                f"written {io.walk_dds.published} (rejected {io.walk_dds.rejected})"
            )
        if io.retarget_dds is not None:
            hands_text += f", RetargetDDS written {io.retarget_dds.published} (rejected {io.retarget_dds.rejected})"
        if io.ref_dds is not None:
            hands_text += f", RefState written {io.ref_dds.published} (rejected {io.ref_dds.rejected})"
        if io.controller_dds is not None:
            hands_text += (
                f", Controller written {io.controller_dds.published} (rejected {io.controller_dds.rejected}, "
                f"session {tick.session_id}, toggle_count {state.record_toggle_count})"
            )
        control = io.control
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
        anchor = retarget.anchor
        shaping_text = (
            f", teleop_state {state.teleop_state.name}, resume_count {state.resume_count} "
            f"(acknowledged {status.converged_resume_count}), converge {converge_text}"
            f" (started {converge.started}, deferred {converge.deferred}), arm hold L:{int(holding[0])} R:{int(holding[1])}"
            f", resume anchor yaw {math.degrees(anchor.yaw):.1f} deg (re-anchored {anchor.realigned})"
        )
        if io.lowstate_dds is not None:
            sample = io.lowstate_dds.latest()
            shaping_text += f", LowState {'none' if sample is None else '%.2fs old' % sample[1]}"
        if io.mode_dds is not None:
            sample = io.mode_dds.latest()
            shaping_text += f", robot mode {'none' if sample is None else sample[0]}"
        viewer_text = ""
        if io.viewer is not None:
            if io.viewer.active:
                viewer_updates, viewer_mean_s, viewer_max_s = io.viewer.take_stats()
                viewer_text = f", viewer {viewer_updates} updates ({1e3 * viewer_mean_s:.2f} ms avg, {1e3 * viewer_max_s:.2f} ms max)"
            else:
                viewer_text = ", viewer off"
        logger.info(
            # solve = headset records retargeted (the headset's record rate); loop = poll / DDS rate.
            "solve %.1f Hz (loop %.1f Hz), IK %.1f ms avg, DDS retarget %d, neck %s%s%s%s%s",
            self._solves / elapsed,
            self.ticks / elapsed,
            1e3 * self._ik_seconds / max(1, self._solves),
            0 if io.retarget_dds is None else io.retarget_dds.published,
            neck_text,
            hands_text,
            control_text,
            shaping_text,
            viewer_text,
        )
        self._window_start = time.monotonic()
        self._solves = 0
        self.ticks = 0
        self._ik_seconds = 0.0


__all__ = ["main"]
