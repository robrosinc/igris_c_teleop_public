"""The control registry (one result per request) and the producer's control step (status cadence, catalog)."""

from __future__ import annotations

from dataclasses import dataclass

import pytest
from igris_c_teleop.control.registry import NO_READING, ControlRegistry, Reading, ReadoutEntry
from igris_c_teleop.control.stage import ControlStage
from igris_c_teleop.link.messages import (
    ControlItem,
    ControlKind,
    ControlOutcome,
    ControlRequestInfo,
    ControlResultInfo,
    ControlTone,
)
from igris_c_teleop.link.types import TeleopState

MODE = ControlItem("robot.mode", ControlKind.READOUT, "MODE")
ESTOP = ControlItem("robot.estop", ControlKind.READOUT, "E-STOP")


class _Value:
    def __init__(self, reading: Reading) -> None:
        self.reading = reading

    def __call__(self) -> Reading:
        return self.reading


@dataclass(frozen=True)
class _Event:
    connection: int
    request: ControlRequestInfo


class _Link:
    def __init__(self) -> None:
        self.catalogs: list = []
        self.statuses: list = []  # (states, send)
        self.results: list = []
        self.requests: list = []
        self.open_connection = 1

    def set_catalog(self, items) -> None:
        self.catalogs.append(tuple(items))

    def set_status(self, states, *, send: bool = True) -> None:
        self.statuses.append((tuple(states), send))

    def take_requests(self) -> list:
        requests, self.requests = self.requests, []
        return requests

    def post_result(self, connection: int, result: ControlResultInfo) -> bool:
        self.results.append((connection, result))
        return connection == self.open_connection


def _registry(mode: _Value, estop: _Value) -> ControlRegistry:
    return ControlRegistry([ReadoutEntry(MODE, mode), ReadoutEntry(ESTOP, estop)])


def test_registry_answers_every_request_once():
    registry = _registry(_Value(Reading("LOW")), _Value(NO_READING))
    assert registry.catalog() == (MODE, ESTOP)
    unknown = registry.handle(ControlRequestInfo(3, "robot.nope"))
    assert (unknown.request_id, unknown.item, unknown.outcome) == (3, "robot.nope", ControlOutcome.REJECTED)
    assert "unknown item" in unknown.detail
    readout = registry.handle(ControlRequestInfo(4, "robot.mode"))
    assert readout.outcome is ControlOutcome.REJECTED and "readout" in readout.detail


def test_registry_reports_a_failing_entry_as_failed():
    class Broken:
        item = ControlItem("x", ControlKind.COMMAND, "X")

        def state(self):
            raise AssertionError("not called")

        def handle(self, request):
            raise RuntimeError("boom")

    answer = ControlRegistry([Broken()]).handle(ControlRequestInfo(9, "x"))
    assert answer.outcome is ControlOutcome.FAILED and "boom" in answer.detail


def test_registry_refuses_duplicate_ids_and_readouts_need_the_readout_kind():
    with pytest.raises(ValueError, match="not unique"):
        ControlRegistry([ReadoutEntry(MODE, _Value(NO_READING)), ReadoutEntry(MODE, _Value(NO_READING))])
    with pytest.raises(ValueError, match="READOUT"):
        ReadoutEntry(ControlItem("x", ControlKind.COMMAND, "X"), _Value(NO_READING))


def test_readout_state_and_a_failing_reader():
    def broken() -> Reading:
        raise RuntimeError("no sample")

    entry = ReadoutEntry(MODE, broken)
    state = entry.state()
    assert (state.valid, state.text, state.age_ms) == (False, "-", 0)
    assert entry.read_errors == 1
    state = ReadoutEntry(MODE, _Value(Reading("STOP", ControlTone.CAUTION, age_s=0.0425))).state()
    assert (state.valid, state.text, state.tone, state.age_ms, state.available) == (
        True,
        "STOP",
        ControlTone.CAUTION,
        42,
        True,
    )


def test_stage_publishes_catalog_and_sends_status_on_change_or_keepalive():
    mode, estop = _Value(Reading("LOW", age_s=0.01)), _Value(Reading("RELEASED", age_s=0.2))
    registry, link = _registry(mode, estop), _Link()
    stage = ControlStage(status_period_s=0.1, keepalive_s=1.0)

    stage.step(link, registry, now=10.0)
    assert link.catalogs == [(MODE, ESTOP)]
    assert len(link.statuses) == 1 and link.statuses[-1][1] is True

    stage.step(link, registry, now=10.05)  # within the period: nothing rebuilt
    assert len(link.statuses) == 1

    mode.reading = Reading("LOW", age_s=0.11)  # only the age changed: stored, not sent
    stage.step(link, registry, now=10.2)
    assert link.statuses[-1][1] is False and link.statuses[-1][0][0].age_ms == 110

    estop.reading = Reading("PRESSED", ControlTone.ALARM, age_s=0.0)  # a shown change: sent
    stage.step(link, registry, now=10.3)
    assert link.statuses[-1][1] is True and link.statuses[-1][0][1].text == "PRESSED"

    stage.step(link, registry, now=11.0)  # same values, keepalive not reached
    assert link.statuses[-1][1] is False
    stage.step(link, registry, now=11.31)  # keepalive since the last one sent
    assert link.statuses[-1][1] is True
    assert link.catalogs == [(MODE, ESTOP)]
    assert stage.status_sent == 3


def test_stage_answers_each_request_with_one_result():
    registry, link = _registry(_Value(Reading("LOW")), _Value(NO_READING)), _Link()
    stage = ControlStage()
    link.requests = [
        _Event(1, ControlRequestInfo(5, "robot.mode", TeleopState.STOPPED)),
        _Event(2, ControlRequestInfo(6, "robot.nope", TeleopState.PAUSED)),  # its connection has ended
    ]
    stage.step(link, registry, now=0.0)
    assert [(connection, result.request_id, result.outcome) for connection, result in link.results] == [
        (1, 5, ControlOutcome.REJECTED),
        (2, 6, ControlOutcome.REJECTED),
    ]
    assert stage.requests == 2
    stage.step(link, registry, now=0.01)
    assert len(link.results) == 2


def test_stage_without_link_or_registry_does_nothing():
    ControlStage().step(None, None)
    link = _Link()
    ControlStage().step(link, None)
    assert link.catalogs == [] and link.statuses == []
