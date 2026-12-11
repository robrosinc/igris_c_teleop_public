"""A skeleton reconnection is handled like a resume: ramp from LowState, operator frame re-anchored, id echoed."""

from __future__ import annotations

import math

import numpy as np
import pytest
from igris_c_teleop.link.types import TeleopState
from igris_c_teleop.shaping.anchor import OperatorFrameAnchor
from igris_c_teleop.shaping.converge import (
    TRIGGER_CONNECT,
    TRIGGER_RECONNECT,
    TRIGGER_RESUME,
    ConvergeGate,
    ConvergeStatus,
)

ROOT = 7
HINGES = 6
DT = 0.01
MAX_RATE = 0.6
HAND_RATE = 1.0
RESUME_ID = 41
ROBOT_AT_ZERO = (np.zeros(HINGES), 0.0)  # (measured joint positions, age in seconds)


def make_gate(**kwargs) -> ConvergeGate:
    return ConvergeGate(np.arange(ROOT, ROOT + HINGES), max_rate=MAX_RATE, hand_rate=HAND_RATE, **kwargs)


def live_qpos(value: float = 1.0) -> np.ndarray:
    qpos = np.zeros(ROOT + HINGES)
    qpos[3] = 1.0
    qpos[ROOT:] = value
    return qpos


def tick(
    gate: ConvergeGate,
    qpos: np.ndarray,
    *,
    now: float = 0.0,
    state: TeleopState = TeleopState.ACTIVE,
    edge: bool = False,
    lowstate=ROBOT_AT_ZERO,
    resume: int = RESUME_ID,
) -> ConvergeStatus:
    return gate.update(
        qpos, now=now, teleop_state=state, connected_edge=edge, robot_mode=None, lowstate=lowstate, resume_count=resume
    )


def run_until_idle(gate: ConvergeGate, *, state: TeleopState, limit_s: float = 10.0):
    """Tick the gate at 100 Hz from t = 0 until it stops converging; returns (outputs, statuses)."""

    outputs, statuses, now = [], [], 0.0
    for _ in range(int(limit_s / DT)):
        now += DT
        qpos = live_qpos()
        statuses.append(tick(gate, qpos, now=now, state=state))
        outputs.append(qpos[ROOT:].copy())
        if not statuses[-1].converging:
            break
    return outputs, statuses


def test_reconnection_while_active_ramps_from_lowstate_and_restores_the_echo() -> None:
    gate = make_gate()
    qpos = live_qpos()
    first = tick(gate, qpos, edge=True)
    assert first.trigger == TRIGGER_RECONNECT
    assert first.converging and first.converged_resume_count == 0
    # The first output is the robot's measured pose, not the live reference.
    np.testing.assert_allclose(qpos[ROOT:], 0.0, atol=1e-9)

    outputs, statuses = run_until_idle(gate, state=TeleopState.ACTIVE)
    steps = np.abs(np.diff(np.vstack([np.zeros(HINGES), *outputs]), axis=0))
    assert float(steps.max()) <= MAX_RATE * DT + 1e-9
    assert all(s.converged_resume_count == 0 for s in statuses[:-1])
    assert not statuses[-1].converging
    assert statuses[-1].converged_resume_count == RESUME_ID
    np.testing.assert_allclose(outputs[-1], 1.0, atol=gate.settle_tol)


def test_reconnection_next_to_the_robot_pose_releases_at_once() -> None:
    status = tick(make_gate(), live_qpos(), edge=True, lowstate=(np.full(HINGES, 0.99), 0.0))
    assert status.trigger == TRIGGER_RECONNECT
    assert not status.converging
    assert status.converged_resume_count == RESUME_ID


def test_reconnection_without_a_fresh_lowstate_publishes_nothing_until_one_arrives() -> None:
    gate = make_gate()
    waiting = tick(gate, live_qpos(), edge=True, lowstate=None)
    assert waiting.waiting and waiting.converging and not waiting.publish
    assert waiting.converged_resume_count == 0
    stale = tick(gate, live_qpos(), now=0.01, lowstate=(np.zeros(HINGES), 5.0))
    assert stale.waiting and not stale.publish
    qpos = live_qpos()
    started = tick(gate, qpos, now=0.02)
    assert started.trigger == TRIGGER_RECONNECT and started.publish
    np.testing.assert_allclose(qpos[ROOT:], 0.0, atol=1e-9)


def test_reconnection_while_paused_ramps_but_is_not_echoed() -> None:
    gate = make_gate()
    assert tick(gate, live_qpos(), state=TeleopState.PAUSED, edge=True).trigger == TRIGGER_RECONNECT
    _, statuses = run_until_idle(gate, state=TeleopState.PAUSED)
    assert not statuses[-1].converging
    assert statuses[-1].converged_resume_count == 0


def test_reconnection_in_resuming_and_without_teleop_state_keep_their_triggers() -> None:
    assert tick(make_gate(), live_qpos(), state=TeleopState.RESUMING, edge=True).trigger == TRIGGER_RESUME
    assert tick(make_gate(), live_qpos(), state=TeleopState.UNKNOWN, edge=True, resume=0).trigger == TRIGGER_CONNECT


def test_without_reconnect_trigger_an_active_reconnection_is_passed_through() -> None:
    qpos = live_qpos()
    status = tick(make_gate(reconnect_trigger=False), qpos, edge=True)
    assert status.trigger is None and not status.converging
    assert status.converged_resume_count == 0
    np.testing.assert_array_equal(qpos, live_qpos())
    legacy = tick(make_gate(reconnect_trigger=False), live_qpos(), state=TeleopState.UNKNOWN, edge=True, resume=0)
    assert legacy.trigger == TRIGGER_CONNECT


def test_a_disabled_gate_echoes_an_active_reconnection_at_once() -> None:
    qpos = live_qpos()
    status = tick(make_gate(enabled=False), qpos, edge=True, lowstate=None)
    assert not status.converging and status.converged_resume_count == RESUME_ID
    np.testing.assert_array_equal(qpos, live_qpos())


@pytest.mark.parametrize("reconnect_trigger", [True, False])
def test_hand_command_after_a_skeleton_loss(reconnect_trigger: bool) -> None:
    gate = make_gate(reconnect_trigger=reconnect_trigger)
    # Before the loss: no ramp, the command passes through and is remembered.
    tick(gate, live_qpos(0.0))
    np.testing.assert_allclose(gate.shape_hand(np.full(12, 0.2), 0.0), 0.2)
    gate.reset()
    # Reconnection one second later with another hand command.
    tick(gate, live_qpos(), now=1.0, edge=True)
    assert gate.active == reconnect_trigger
    gate.shape_hand(np.full(12, 0.9), 1.0)
    second = gate.shape_hand(np.full(12, 0.9), 1.0 + DT)
    if reconnect_trigger:
        # Rate-limited from the command before the loss (the limiter caps the first step's dt at 0.1 s).
        assert float(second.max()) <= 0.2 + HAND_RATE * 0.1 + HAND_RATE * DT + 1e-9
    else:
        # Rule before 2026-12-10: no ramp and a forgotten command, so the new one passes at once.
        np.testing.assert_allclose(second, 0.9)


def skeleton(heading: float, center: tuple[float, float]) -> dict:
    """Hips and feet of an operator standing at ``center`` and facing ``heading`` (identity orientations)."""

    c, s = math.cos(heading), math.sin(heading)
    quat = np.array([1.0, 0.0, 0.0, 0.0])

    def at(x: float, y: float, z: float) -> list:
        return [np.array([center[0] + c * x - s * y, center[1] + s * x + c * y, z]), quat.copy()]

    return {
        "Left_Hip": at(0.0, 0.1, 0.9),
        "Right_Hip": at(0.0, -0.1, 0.9),
        "Left_Foot": at(0.0, 0.1, 0.0),
        "Right_Foot": at(0.0, -0.1, 0.0),
    }


def placement(human: dict) -> tuple[float, np.ndarray]:
    line = human["Right_Hip"][0][:2] - human["Left_Hip"][0][:2]
    center = (human["Left_Foot"][0][:2] + human["Right_Foot"][0][:2]) / 2.0
    return math.atan2(line[1], line[0]), center


def test_anchor_re_fixes_the_operator_frame_on_a_connection_edge() -> None:
    anchor = OperatorFrameAnchor()
    before = anchor.update(skeleton(0.0, (0.0, 0.0)), teleop_state=TeleopState.ACTIVE, resume_count=RESUME_ID)
    anchor.reset()
    # The operator turned 40 degrees and walked while the stream was lost; the headset stayed Active.
    moved = skeleton(math.radians(40.0), (0.7, -0.3))
    after = anchor.update(moved, teleop_state=TeleopState.ACTIVE, resume_count=RESUME_ID, connected_edge=True)
    heading_before, center_before = placement(before)
    heading_after, center_after = placement(after)
    assert anchor.realigned == 1
    assert math.isclose(heading_after, heading_before, abs_tol=1e-9)
    np.testing.assert_allclose(center_after, center_before, atol=1e-9)
    # Height is never touched.
    assert after["Left_Hip"][0][2] == pytest.approx(0.9)


def test_anchor_without_the_connection_edge_follows_the_raw_skeleton() -> None:
    anchor = OperatorFrameAnchor()
    anchor.update(skeleton(0.0, (0.0, 0.0)), teleop_state=TeleopState.ACTIVE, resume_count=RESUME_ID)
    anchor.reset()
    moved = skeleton(math.radians(40.0), (0.7, -0.3))
    after = anchor.update(moved, teleop_state=TeleopState.ACTIVE, resume_count=RESUME_ID)
    heading_after, center_after = placement(after)
    assert anchor.realigned == 0
    assert math.isclose(heading_after, math.radians(40.0) - math.pi / 2.0, abs_tol=1e-9)
    np.testing.assert_allclose(center_after, (0.7, -0.3), atol=1e-9)
