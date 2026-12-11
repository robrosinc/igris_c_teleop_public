"""RetargetPreview: when the preview skeleton is retargeted, at what rate, and what leaves it."""

from __future__ import annotations

import numpy as np
import pytest
from igris_c_teleop.link.types import BODY_JOINT_NAMES, PreviewTracking, TeleopState, TrackedPose, VRInputState
from igris_c_teleop.retarget.preview import RetargetPreview

NQ = 38
JOINTS = len(BODY_JOINT_NAMES)


class FakeRetargeter:
    """Stands in for GMR: qpos = root (x of joint 0, 0, 0.9, identity) + 31 hinges at 0.01 * index."""

    model = None

    def __init__(self) -> None:
        self.calls = []

    def retarget(self, human, offset_to_ground=False):
        assert offset_to_ground is True and list(human) == list(BODY_JOINT_NAMES)
        self.calls.append(human)
        qpos = np.zeros(NQ)
        qpos[0:3] = (human[BODY_JOINT_NAMES[0]][0][0], 0.0, 0.9)
        qpos[3] = 1.0
        qpos[7:] = 0.01 * np.arange(31)
        return qpos


class FakeNeck:
    def __init__(self) -> None:
        self.angles = []

    def apply(self, qpos, angles):
        self.angles.append(angles)
        qpos[-1] = 9.0  # visible in the sample: the override ran on the preview's own qpos
        return angles


def skeleton(x: float = 0.0) -> tuple[TrackedPose, ...]:
    return tuple(
        TrackedPose(position_m=(x, 0.0, 1.0), quat_wxyz=(1.0, 0.0, 0.0, 0.0), valid=True) for _ in range(JOINTS)
    )


def record(*, x=0.0, state=TeleopState.PAUSED, source_ns=1, main=True, preview=True, connected=True) -> VRInputState:
    return VRInputState(
        connected=connected,
        body_joints=skeleton(-5.0) if main else (),
        teleop_state=state,
        source_timestamp_ns=source_ns,
        preview=PreviewTracking(body_joints=skeleton(x)) if preview else None,
    )


def make(fps: float = 30.0) -> tuple[RetargetPreview, FakeRetargeter, FakeNeck]:
    retargeter, neck = FakeRetargeter(), FakeNeck()
    return (
        RetargetPreview("robot", actual_human_height=1.65, fps=fps, retargeter=retargeter, neck=neck),
        retargeter,
        neck,
    )


def test_sample_carries_the_preview_skeleton_not_the_main_one():
    preview, retargeter, neck = make()
    sample = preview.update(record(x=0.25), now=10.0)
    assert sample.base_position_m == (0.25, 0.0, 0.9) and sample.base_quat_wxyz == (1.0, 0.0, 0.0, 0.0)
    assert len(sample.joints) == 31 and sample.joints[1] == pytest.approx(0.01) and sample.joints[-1] == 9.0
    assert sample.seq == 1 and sample.stamp_ns > 0
    assert len(retargeter.calls) == 1 and len(neck.angles) == 1 and preview.computed == 1


@pytest.mark.parametrize("main", [True, False])
@pytest.mark.parametrize("state", [TeleopState.STOPPED, TeleopState.COUNTDOWN, TeleopState.PAUSED])
def test_computed_while_the_robot_does_not_follow(state, main):
    preview, _, _ = make()
    assert preview.update(record(state=state, main=main), now=0.0) is not None


@pytest.mark.parametrize("state", [TeleopState.RESUMING, TeleopState.ACTIVE])
def test_not_computed_while_the_robot_follows(state):
    preview, retargeter, _ = make()
    assert preview.update(record(state=state), now=0.0) is None and retargeter.calls == []


def test_nothing_without_a_preview_or_a_connection():
    preview, retargeter, _ = make()
    assert preview.update(record(preview=False), now=0.0) is None
    assert preview.update(record(connected=False), now=0.0) is None
    short = VRInputState(connected=True, preview=PreviewTracking(body_joints=skeleton()[:5]))
    assert preview.update(short, now=0.0) is None and retargeter.calls == []


def test_a_record_polled_again_is_not_retargeted_again():
    preview, retargeter, _ = make(fps=1000.0)
    assert preview.update(record(source_ns=5), now=0.00) is not None
    assert preview.update(record(source_ns=5), now=0.01) is None
    assert preview.update(record(source_ns=6), now=0.02).seq == 2
    assert len(retargeter.calls) == 2


def test_rate_cap():
    preview, retargeter, _ = make(fps=30.0)
    sent = 0
    for tick in range(100):  # 1 s of 100 Hz ticks, a new record on every tick
        sent += preview.update(record(source_ns=tick + 1), now=0.01 * tick) is not None
    assert 25 <= sent <= 30 and len(retargeter.calls) == sent
    with pytest.raises(ValueError):
        RetargetPreview("robot", actual_human_height=1.65, fps=0.0, retargeter=FakeRetargeter(), neck=FakeNeck())
