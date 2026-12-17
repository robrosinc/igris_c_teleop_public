"""``COMMAND`` items: a button whose request starts an action on the robot side, answered when the action answers.

The entry answers at once what it can decide itself: the item is off in this run (``unavailable``), the headset is
in a state the item does not take requests in, ``blocked()`` gives a reason the request would be refused now, or
``skip()`` says there is nothing to do (the answer is then ACCEPTED and nothing is sent). Otherwise it hands the
request to ``start``, which runs the action on a worker and finishes the :class:`~.registry.Deferred` with the
result. ``start`` returns a non-empty text when the service is still busy with an earlier request: the answer is
BUSY with that text and nothing is queued (vr_link 3.2 README).
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Collection

from ..link.messages.control import (
    ControlItem,
    ControlItemState,
    ControlKind,
    ControlOutcome,
    ControlRequestInfo,
    ControlResultInfo,
)
from ..link.types import TeleopState
from .number import SETTLED_STATES
from .registry import Deferred, result

logger = logging.getLogger("igris_c_teleop.control")

ALL_STATES: frozenset[TeleopState] = frozenset(TeleopState)


def _nothing() -> str:
    return ""


class CommandEntry:
    """A ``COMMAND`` item whose action ``start(deferred)`` begins ("" = started, else why it is busy).

    ``unavailable``: fixed for the run (the output is off); ``allowed_states``: headset states a request is taken in;
    ``blocked()``: why a request would be refused now ("" = available), also shown as the item's reason;
    ``skip()``: why there is nothing to send ("" = send), e.g. the robot is already in the requested mode.
    """

    def __init__(
        self,
        item: ControlItem,
        start: Callable[[Deferred], str],
        *,
        unavailable: str = "",
        allowed_states: Collection[TeleopState] = SETTLED_STATES,
        blocked: Callable[[], str] = _nothing,
        skip: Callable[[], str] = _nothing,
    ) -> None:
        if item.kind is not ControlKind.COMMAND:
            raise ValueError(f"control item {item.id!r} is a {item.kind.name}, not a COMMAND")
        self._item = item
        self._start = start
        self.unavailable = str(unavailable)
        self.allowed_states = frozenset(allowed_states)
        self._blocked = blocked
        self._skip = skip
        self.state_errors = 0

    @property
    def item(self) -> ControlItem:
        return self._item

    def _reason_now(self) -> str:
        """Why the item is unavailable now ("" = available); an error counts as unavailable."""

        if self.unavailable:
            return self.unavailable
        try:
            return self._blocked()
        except Exception:
            self.state_errors += 1
            if self.state_errors in (1, 10, 100) or self.state_errors % 1000 == 0:
                logger.warning(
                    "Command %s: state check failed (%d so far)", self._item.id, self.state_errors, exc_info=True
                )
            return "error on the PC"

    def state(self) -> ControlItemState:
        reason = self._reason_now()
        return ControlItemState(item=self._item.id, available=not reason, reason=reason)

    def handle(self, request: ControlRequestInfo) -> ControlResultInfo | Deferred:
        label = self._item.label
        if self.unavailable:
            return result(request, ControlOutcome.REJECTED, self.unavailable)
        if request.teleop_state not in self.allowed_states:
            allowed = " or ".join(sorted(state.name for state in self.allowed_states))
            return result(
                request,
                ControlOutcome.REJECTED,
                f"{label} is sent only while {allowed} (headset {request.teleop_state.name})",
            )
        reason = self._blocked()
        if reason:
            return result(request, ControlOutcome.REJECTED, reason)
        nothing_to_do = self._skip()
        if nothing_to_do:
            logger.info("Control command %s not sent: %s (headset %s)", label, nothing_to_do, request.teleop_state.name)
            return result(request, ControlOutcome.ACCEPTED)
        deferred = Deferred(request)
        busy = self._start(deferred)
        if busy:
            return result(request, ControlOutcome.BUSY, busy)
        return deferred


__all__ = ["ALL_STATES", "CommandEntry"]
