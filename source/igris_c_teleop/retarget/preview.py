"""Retarget preview: the robot pose the operator's live skeleton would give, for the headset only.

While the session is stopped, counting down or paused the headset sends its
live skeleton next to (or instead of) the frozen one as
``OperatorState.preview`` (vr_link 3.1). This module retargets it on its own
retargeting instance, so the warm start of the robot's reference path is never
touched, and returns the result for the display-only DDS topic
``teleop/retarget_preview``.

Not applied on purpose: the operator frame anchor, arm hold and the
convergence ramp. They shape the robot's reference; the preview shows the raw
retargeting result plus the neck override. Nothing here is a robot command.
"""

from __future__ import annotations

import time

import numpy as np

from ..link.messages.teleop_dds import RetargetPreviewSample
from ..link.types import BODY_JOINT_NAMES, TeleopState, VRInputState
from ..uplink.headset_source import build_human_data
from .neck import NeckOverride, head_relative_neck_angles
from .retarget_frame import FREE_JOINT_QPOS_SIZE

DEFAULT_PREVIEW_FPS = 30.0
# In these states the robot follows the operator: the reference itself is the picture, no preview is computed.
LIVE_REFERENCE_STATES = (TeleopState.RESUMING, TeleopState.ACTIVE)


class RetargetPreview:
    """Rate-capped retargeting of ``VRInputState.preview`` on a private retargeting instance."""

    def __init__(
        self,
        robot: str,
        *,
        actual_human_height: float,
        fps: float = DEFAULT_PREVIEW_FPS,
        yaw_sign: float = 1.0,
        pitch_sign: float = 1.0,
        retargeter=None,
        neck: NeckOverride | None = None,
    ) -> None:
        if not fps > 0.0:
            raise ValueError("preview fps must be positive")
        if retargeter is None:
            from .gmr import GeneralMotionRetargeting

            retargeter = GeneralMotionRetargeting(
                src_human="vr", tgt_robot=robot, actual_human_height=actual_human_height, verbose=False
            )
        self._retargeter = retargeter
        self._neck = (
            neck if neck is not None else NeckOverride(retargeter.model, yaw_sign=yaw_sign, pitch_sign=pitch_sign)
        )
        self.fps = float(fps)
        self._period_s = 1.0 / self.fps
        self._last_time: float | None = None
        self._last_source_ns = 0
        self._seq = 0
        self.computed = 0
        self.last_ik_seconds = 0.0

    def update(self, state: VRInputState, *, now: float | None = None) -> RetargetPreviewSample | None:
        """Retarget the record's preview skeleton; None when there is nothing new to show.

        ``now`` is a monotonic time in seconds (default ``time.monotonic()``).
        """

        preview = state.preview
        if not state.connected or preview is None or len(preview.body_joints) != len(BODY_JOINT_NAMES):
            return None
        if state.teleop_state in LIVE_REFERENCE_STATES:
            return None
        source_ns = int(getattr(state, "source_timestamp_ns", 0) or 0)
        if source_ns and source_ns == self._last_source_ns:
            return None  # the record of the previous tick, polled again
        now = time.monotonic() if now is None else now
        # Half a loop tick of slack so a cap equal to the record rate does not drop every other record.
        if self._last_time is not None and now - self._last_time < self._period_s - 1e-3:
            return None
        self._last_time = now
        self._last_source_ns = source_ns

        live = VRInputState(connected=True, body_joints=preview.body_joints, head=preview.head)
        started = time.perf_counter()
        qpos = np.array(self._retargeter.retarget(build_human_data(live), offset_to_ground=True), dtype=np.float64)
        self._neck.apply(qpos, head_relative_neck_angles(live))
        self.last_ik_seconds = time.perf_counter() - started
        self.computed += 1
        self._seq += 1
        return RetargetPreviewSample(
            joints=tuple(float(v) for v in qpos[FREE_JOINT_QPOS_SIZE:]),
            base_position_m=tuple(float(v) for v in qpos[0:3]),
            base_quat_wxyz=tuple(float(v) for v in qpos[3:FREE_JOINT_QPOS_SIZE]),
            seq=self._seq,
            stamp_ns=time.time_ns(),
        )


__all__ = ["DEFAULT_PREVIEW_FPS", "LIVE_REFERENCE_STATES", "RetargetPreview"]
