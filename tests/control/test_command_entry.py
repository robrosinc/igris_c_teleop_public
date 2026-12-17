"""COMMAND entries: what they answer at once, what they hand to a worker, and how the stage sends a later answer."""

from __future__ import annotations

from dataclasses import dataclass

import pytest
from igris_c_teleop.control.command import ALL_STATES, CommandEntry
from igris_c_teleop.control.registry import ControlRegistry, Deferred, result
from igris_c_teleop.control.stage import ControlStage
from igris_c_teleop.link.messages import ControlItem, ControlKind, ControlOutcome, ControlRequestInfo
from igris_c_teleop.link.types import TeleopState

GO = ControlItem("robot.go", ControlKind.COMMAND, "GO")


def _request(state: TeleopState = TeleopState.PAUSED, request_id: int = 1) -> ControlRequestInfo:
    return ControlRequestInfo(request_id=request_id, item=GO.id, teleop_state=state)


class _Starter:
    """Records what it was handed; ``busy`` makes it refuse."""

    def __init__(self, busy: str = "") -> None:
        self.busy = busy
        self.started: list[Deferred] = []

    def __call__(self, deferred: Deferred) -> str:
        if self.busy:
            return self.busy
        self.started.append(deferred)
        return ""


def test_only_command_items_are_taken() -> None:
    with pytest.raises(ValueError, match="not a COMMAND"):
        CommandEntry(ControlItem("x", ControlKind.READOUT, "X"), _Starter())


def test_state_shows_the_fixed_or_current_reason() -> None:
    assert CommandEntry(GO, _Starter()).state().available
    off = CommandEntry(GO, _Starter(), unavailable="off on the PC (--x)").state()
    assert (off.available, off.reason) == (False, "off on the PC (--x)")
    blocked = CommandEntry(GO, _Starter(), blocked=lambda: "the robot is stopped").state()
    assert (blocked.available, blocked.reason) == (False, "the robot is stopped")


def test_a_failing_state_check_reads_as_unavailable() -> None:
    def broken() -> str:
        raise RuntimeError("no reader")

    entry = CommandEntry(GO, _Starter(), blocked=broken)
    state = entry.state()
    assert (state.available, state.reason, entry.state_errors) == (False, "error on the PC", 1)


def test_answers_given_at_once() -> None:
    starter = _Starter()
    off = CommandEntry(GO, starter, unavailable="off").handle(_request())
    assert (off.outcome, off.detail) == (ControlOutcome.REJECTED, "off")
    active = CommandEntry(GO, starter).handle(_request(TeleopState.ACTIVE))
    assert active.outcome is ControlOutcome.REJECTED
    assert active.detail == "GO is sent only while PAUSED or STOPPED (headset ACTIVE)"
    blocked = CommandEntry(GO, starter, blocked=lambda: "HOME first").handle(_request())
    assert (blocked.outcome, blocked.detail) == (ControlOutcome.REJECTED, "HOME first")
    already = CommandEntry(GO, starter, skip=lambda: "already there").handle(_request())
    assert (already.outcome, already.detail) == (ControlOutcome.ACCEPTED, "")
    busy = CommandEntry(GO, _Starter(busy="HOME is still waiting for the robot")).handle(_request())
    assert (busy.outcome, busy.detail) == (ControlOutcome.BUSY, "HOME is still waiting for the robot")
    assert starter.started == []


def test_any_state_entry_takes_requests_while_active() -> None:
    starter = _Starter()
    answer = CommandEntry(GO, starter, allowed_states=ALL_STATES).handle(_request(TeleopState.ACTIVE))
    assert isinstance(answer, Deferred) and starter.started == [answer]


def test_a_started_command_is_answered_later_through_its_deferred() -> None:
    starter = _Starter()
    registry = ControlRegistry([CommandEntry(GO, starter)])
    answer = registry.handle(_request(request_id=9))
    assert isinstance(answer, Deferred) and answer.result() is None
    answer.finish(result(answer.request, ControlOutcome.ACCEPTED, "WALKMODE_ON accepted"))
    assert answer.result().outcome is ControlOutcome.ACCEPTED
    with pytest.raises(RuntimeError, match="answered twice"):
        answer.finish(result(answer.request, ControlOutcome.FAILED))


@dataclass(frozen=True)
class _Event:
    connection: int
    request: ControlRequestInfo


class _Link:
    def __init__(self) -> None:
        self.requests: list = []
        self.results: list = []
        self.open_connection = 1

    def set_catalog(self, items) -> None:
        pass

    def set_status(self, states, *, send: bool = True) -> None:
        pass

    def take_requests(self) -> list:
        requests, self.requests = self.requests, []
        return requests

    def post_result(self, connection, answer) -> bool:
        self.results.append((connection, answer))
        return connection == self.open_connection


def test_the_stage_sends_a_later_answer_on_the_requests_connection() -> None:
    starter = _Starter()
    registry = ControlRegistry([CommandEntry(GO, starter)])
    link = _Link()
    stage = ControlStage()
    link.requests = [_Event(1, _request(request_id=5)), _Event(1, _request(request_id=6))]
    stage.step(link, registry, now=0.0)
    assert link.results == [] and stage.pending == 2
    first, second = starter.started
    second.finish(result(second.request, ControlOutcome.REJECTED, "Control mode is already 2."))
    stage.step(link, registry, now=0.01)
    assert [(c, r.request_id, r.outcome) for c, r in link.results] == [(1, 6, ControlOutcome.REJECTED)]
    assert stage.pending == 1
    # The connection ends before the robot answers: the link drops the result, the stage forgets it.
    link.open_connection = 2
    first.finish(result(first.request, ControlOutcome.ACCEPTED))
    stage.step(link, registry, now=0.02)
    assert [(c, r.request_id) for c, r in link.results] == [(1, 6), (1, 5)]
    assert stage.pending == 0
