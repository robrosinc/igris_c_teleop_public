"""NUMBER entries: the grid, the headset states that may change a value, unavailable items, the state sent."""

from __future__ import annotations

import math

import pytest
from igris_c_teleop.control.number import NumberEntry, format_number, grid_value
from igris_c_teleop.control.registry import ControlRegistry
from igris_c_teleop.link.messages import ControlItem, ControlKind, ControlOutcome, ControlPage, ControlRequestInfo
from igris_c_teleop.link.types import TeleopState

SPEED = ControlItem(
    "teleop.walk_speed",
    ControlKind.NUMBER,
    "WALK SPEED",
    page=ControlPage.SETTINGS,
    min_value=0.25,
    max_value=1.0,
    step=0.05,
    decimals=2,
    unit="m/s",
)
RATE = ControlItem("x.rate", ControlKind.NUMBER, "RATE", min_value=0.3, max_value=1.0, step=0.1, decimals=1)


class _Box:
    def __init__(self, value: float) -> None:
        self.value = value
        self.sets: list[float] = []

    def get(self) -> float:
        return self.value

    def set(self, value: float) -> None:
        self.sets.append(value)
        self.value = value


def _request(number: float, state: TeleopState = TeleopState.PAUSED, item: str = SPEED.id) -> ControlRequestInfo:
    return ControlRequestInfo(request_id=7, item=item, teleop_state=state, number=number)


@pytest.mark.parametrize(
    ("value", "expected"),
    [(0.25, 0.25), (0.5, 0.5), (0.75, 0.75), (1.0, 1.0), (0.7500000000000001, 0.75), (0.30000000000000004, 0.3)],
)
def test_grid_points_are_accepted_and_snapped(value: float, expected: float) -> None:
    item = RATE if value == 0.30000000000000004 else SPEED
    assert grid_value(item, value) == expected


@pytest.mark.parametrize("value", [0.27, 0.2, 0.0, 1.05, 1.0001, -0.25, math.nan, math.inf])
def test_values_off_the_grid_or_out_of_range_are_refused(value: float) -> None:
    assert grid_value(SPEED, value) is None


def test_the_grid_point_of_a_long_sum_has_no_binary_noise() -> None:
    # 0.25 + 10 * 0.05 is 0.7500000000000001 in binary: the snapped value is the decimal one.
    assert grid_value(SPEED, 0.25 + 10 * 0.05) == 0.75
    assert format_number(SPEED, 0.75) == "0.75 m/s"
    assert format_number(RATE, 0.8) == "0.8"


def test_state_carries_the_value_in_use_and_its_text() -> None:
    box = _Box(0.5)
    entry = NumberEntry(SPEED, box.get, box.set)
    state = entry.state()
    assert state.available and state.valid and state.age_ms == 0
    assert state.number == 0.5 and state.text == "0.50 m/s"
    box.value = 0.65
    assert entry.state().number == 0.65 and entry.state().text == "0.65 m/s"


@pytest.mark.parametrize("state", [TeleopState.STOPPED, TeleopState.PAUSED])
def test_a_grid_value_is_set_while_stopped_or_paused(state: TeleopState) -> None:
    box = _Box(0.5)
    entry = NumberEntry(SPEED, box.get, box.set)
    answer = entry.handle(_request(0.75, state))
    assert answer.outcome is ControlOutcome.ACCEPTED and answer.request_id == 7 and answer.item == SPEED.id
    assert box.sets == [0.75] and entry.state().number == 0.75


@pytest.mark.parametrize(
    "state", [TeleopState.ACTIVE, TeleopState.RESUMING, TeleopState.COUNTDOWN, TeleopState.UNKNOWN]
)
def test_other_headset_states_are_refused_and_change_nothing(state: TeleopState) -> None:
    box = _Box(0.5)
    answer = NumberEntry(SPEED, box.get, box.set).handle(_request(0.75, state))
    assert answer.outcome is ControlOutcome.REJECTED
    assert "pause first" in answer.detail and state.name in answer.detail
    assert box.sets == []


def test_off_grid_requests_are_refused_with_the_grid() -> None:
    box = _Box(0.5)
    answer = NumberEntry(SPEED, box.get, box.set).handle(_request(0.27))
    assert answer.outcome is ControlOutcome.REJECTED
    assert answer.detail == "0.27 is not one of 0.25 m/s .. 1.00 m/s in steps of 0.05"
    assert box.sets == []


def test_the_same_value_is_accepted_without_a_change() -> None:
    box = _Box(0.5)
    answer = NumberEntry(SPEED, box.get, box.set).handle(_request(0.5))
    assert answer.outcome is ControlOutcome.ACCEPTED and box.sets == []


def test_an_unavailable_item_shows_no_value_and_refuses_with_its_reason() -> None:
    box = _Box(0.5)
    entry = NumberEntry(SPEED, box.get, box.set, unavailable="cmd_vel is off on the PC (--no_walk_dds)")
    state = entry.state()
    assert not state.available and not state.valid
    assert state.reason == "cmd_vel is off on the PC (--no_walk_dds)" and state.text == "-"
    answer = entry.handle(_request(0.75))
    assert answer.outcome is ControlOutcome.REJECTED and answer.detail == state.reason
    assert box.sets == []


def test_a_start_value_off_the_grid_is_shown_as_it_is() -> None:
    box = _Box(1.2)
    entry = NumberEntry(SPEED, box.get, box.set)
    assert entry.state().number == 1.2 and entry.state().text == "1.20 m/s"
    assert entry.handle(_request(1.0)).outcome is ControlOutcome.ACCEPTED and box.value == 1.0


def test_the_registry_answers_through_the_entry() -> None:
    box = _Box(0.5)
    registry = ControlRegistry([NumberEntry(SPEED, box.get, box.set)])
    assert registry.handle(_request(0.6)).outcome is ControlOutcome.ACCEPTED and box.value == 0.6
    assert registry.status()[0].number == 0.6


def test_only_number_items_with_a_usable_grid_are_entries() -> None:
    with pytest.raises(ValueError, match="not a NUMBER"):
        NumberEntry(ControlItem("x", ControlKind.READOUT, "X"), lambda: 0.0, lambda value: None)
    with pytest.raises(ValueError, match="no usable grid"):
        NumberEntry(ControlItem("x", ControlKind.NUMBER, "X", step=0.0), lambda: 0.0, lambda value: None)
