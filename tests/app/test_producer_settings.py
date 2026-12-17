"""TELEOP · PC: the three values reach the objects that use them (walk command, convergence ramp) and nothing else."""

from __future__ import annotations

import logging

import numpy as np
import pytest
from igris_c_teleop.app.producer.settings import (
    ITEM_CONVERGE_RATE,
    ITEM_TURN_RATE,
    ITEM_WALK_SPEED,
    ITEMS,
    SECTION,
    teleop_setting_entries,
)
from igris_c_teleop.control.number import grid_value
from igris_c_teleop.control.registry import ControlRegistry
from igris_c_teleop.link.messages import ControlKind, ControlOutcome, ControlPage, ControlRequestInfo
from igris_c_teleop.link.types import ControllerInput, TeleopState, VRInputState
from igris_c_teleop.shaping.converge import ConvergeGate
from igris_c_teleop.uplink.walk import DEFAULT_MAX_LINEAR, DEFAULT_MAX_YAW_RATE, ThumbstickWalk

ROOT = 7
HINGES = 6
DT = 0.01
FULL_STICKS = VRInputState(
    left_input=ControllerInput(thumbstick=(0.0, 1.0)), right_input=ControllerInput(thumbstick=(1.0, 0.0))
)


def _request(item: str, number: float, state: TeleopState = TeleopState.PAUSED) -> ControlRequestInfo:
    return ControlRequestInfo(request_id=1, item=item, teleop_state=state, number=number)


def _registry(walk: ThumbstickWalk, gate: ConvergeGate, **kwargs) -> ControlRegistry:
    return ControlRegistry(teleop_setting_entries(walk, gate, **kwargs))


def test_items_are_numbers_on_the_settings_page_with_the_owner_ranges() -> None:
    assert [item.id for item in ITEMS] == [ITEM_WALK_SPEED, ITEM_TURN_RATE, ITEM_CONVERGE_RATE]
    assert [item.label for item in ITEMS] == ["WALK SPEED", "TURN RATE", "CONVERGE RATE"]
    for item in ITEMS:
        assert item.kind is ControlKind.NUMBER and item.page is ControlPage.SETTINGS and item.section == SECTION
    grids = {item.id: (item.min_value, item.max_value, item.step, item.decimals, item.unit) for item in ITEMS}
    assert grids == {
        ITEM_WALK_SPEED: (0.25, 1.0, 0.05, 2, "m/s"),
        ITEM_TURN_RATE: (0.3, 1.0, 0.1, 1, "rad/s"),
        ITEM_CONVERGE_RATE: (0.5, 1.5, 0.1, 1, "rad/s"),
    }


def test_the_command_line_defaults_lie_on_the_grids() -> None:
    items = {item.id: item for item in ITEMS}
    assert grid_value(items[ITEM_WALK_SPEED], DEFAULT_MAX_LINEAR) == DEFAULT_MAX_LINEAR
    assert grid_value(items[ITEM_TURN_RATE], DEFAULT_MAX_YAW_RATE) == DEFAULT_MAX_YAW_RATE
    assert grid_value(items[ITEM_CONVERGE_RATE], 0.6) == 0.6  # --converge_max_rad_s default


def test_walk_values_scale_the_next_walk_command() -> None:
    walk, gate = ThumbstickWalk(), ConvergeGate(np.arange(ROOT, ROOT + HINGES))
    registry = _registry(walk, gate)
    before = walk.command(FULL_STICKS, active=True)
    assert before.vx == pytest.approx(0.5) and before.yaw_rate == pytest.approx(-0.8)

    assert registry.handle(_request(ITEM_WALK_SPEED, 0.75)).outcome is ControlOutcome.ACCEPTED
    assert registry.handle(_request(ITEM_TURN_RATE, 0.4)).outcome is ControlOutcome.ACCEPTED
    after = walk.command(FULL_STICKS, active=True)
    assert after.vx == pytest.approx(0.75) and after.yaw_rate == pytest.approx(-0.4)
    states = {state.item: state for state in registry.status()}
    assert states[ITEM_WALK_SPEED].text == "0.75 m/s" and states[ITEM_TURN_RATE].text == "0.4 rad/s"
    assert gate.max_rate == 0.6  # untouched


def test_a_walk_value_is_not_changed_while_active() -> None:
    walk = ThumbstickWalk()
    registry = _registry(walk, ConvergeGate(np.arange(ROOT, ROOT + HINGES)))
    answer = registry.handle(_request(ITEM_WALK_SPEED, 0.75, TeleopState.ACTIVE))
    assert answer.outcome is ControlOutcome.REJECTED and walk.max_linear == 0.5


def _live_qpos() -> np.ndarray:
    qpos = np.zeros(ROOT + HINGES)
    qpos[3] = 1.0
    qpos[ROOT:] = 1.0
    return qpos


def _tick(gate: ConvergeGate, now: float, *, edge: bool = False):
    qpos = _live_qpos()
    status = gate.update(
        qpos,
        now=now,
        teleop_state=TeleopState.ACTIVE,
        connected_edge=edge,
        robot_mode=None,
        lowstate=(np.zeros(HINGES), 0.0),
        resume_count=41,
    )
    return status, qpos[ROOT:].copy()


def _ramp_steps(gate: ConvergeGate, start: float, *, change=None) -> tuple[list[float], float]:
    """Run one ramp (started by a reconnection edge) at 100 Hz; ``change`` is called after the 10th tick. Returns
    the per-tick joint steps and the end time."""

    status, previous = _tick(gate, start, edge=True)
    assert status.converging
    steps, now = [], start
    for index in range(1000):
        now += DT
        status, output = _tick(gate, now)
        steps.append(float(np.max(np.abs(output - previous))))
        previous = output
        if index == 10 and change is not None:
            change()
        if not status.converging:
            break
    return steps, now


def test_the_converge_rate_applies_from_the_next_ramp() -> None:
    gate = ConvergeGate(np.arange(ROOT, ROOT + HINGES), max_rate=0.6)
    registry = _registry(ThumbstickWalk(), gate)

    def change() -> None:
        assert registry.handle(_request(ITEM_CONVERGE_RATE, 1.2)).outcome is ControlOutcome.ACCEPTED

    # 1 rad gap: the running ramp keeps its 0.6 rad/s cap after the change ...
    first, end = _ramp_steps(gate, 0.0, change=change)
    assert gate.max_rate == 1.2
    assert max(first) <= 0.6 * DT * 1.001 and max(first) > 0.55 * DT
    # ... the next ramp runs at the new cap.
    second, _ = _ramp_steps(gate, end + 1.0)
    assert max(second) <= 1.2 * DT * 1.001 and max(second) > 1.1 * DT
    assert len(second) < len(first)


def test_outputs_that_are_off_make_their_items_unavailable() -> None:
    registry = _registry(
        ThumbstickWalk(),
        ConvergeGate(np.arange(ROOT, ROOT + HINGES)),
        walk_off="cmd_vel is off on the PC (--no_walk_dds)",
        converge_off="the convergence ramp is off on the PC (--no_converge)",
    )
    states = {state.item: state for state in registry.status()}
    assert not any(state.available for state in states.values())
    assert states[ITEM_TURN_RATE].reason == "cmd_vel is off on the PC (--no_walk_dds)"
    assert states[ITEM_CONVERGE_RATE].reason == "the convergence ramp is off on the PC (--no_converge)"
    assert registry.handle(_request(ITEM_WALK_SPEED, 0.75)).outcome is ControlOutcome.REJECTED


def test_a_ramp_without_a_rate_cap_keeps_it() -> None:
    gate = ConvergeGate(np.arange(ROOT, ROOT + HINGES), max_rate=0.0)
    registry = _registry(ThumbstickWalk(), gate)
    state = {state.item: state for state in registry.status()}[ITEM_CONVERGE_RATE]
    assert not state.available and "--converge_max_rad_s 0" in state.reason
    assert registry.handle(_request(ITEM_CONVERGE_RATE, 1.0)).outcome is ControlOutcome.REJECTED
    assert gate.max_rate == 0.0


def test_a_start_value_off_the_grid_is_kept_and_logged(caplog: pytest.LogCaptureFixture) -> None:
    walk = ThumbstickWalk(max_linear=1.2)
    with caplog.at_level(logging.WARNING, logger="igris_c_teleop"):
        registry = _registry(walk, ConvergeGate(np.arange(ROOT, ROOT + HINGES)))
    assert walk.max_linear == 1.2
    assert "WALK SPEED starts at 1.20 m/s (--walk_max_linear), off the menu's grid" in caplog.text
    assert {state.item: state for state in registry.status()}[ITEM_WALK_SPEED].number == 1.2
    assert registry.handle(_request(ITEM_WALK_SPEED, 1.25)).outcome is ControlOutcome.REJECTED
    assert registry.handle(_request(ITEM_WALK_SPEED, 1.0)).outcome is ControlOutcome.ACCEPTED
