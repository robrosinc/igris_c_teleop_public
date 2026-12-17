"""The producer loop's control-plane step: requests -> results, and the item status (vr_link 3.2, port 9102).

Runs every tick whether a skeleton arrives or not (a Stopped headset sends no pose but may send requests). Opens
nothing: the link (``link.network.uplink_control.UplinkControl``) and the registry are handed to each call, None when
the control plane is off.
"""

from __future__ import annotations

import dataclasses
import logging
import math
import time
from collections.abc import Sequence
from typing import Protocol

from ..link.messages.control import ControlItem, ControlItemState, ControlRequestInfo, ControlResultInfo, ControlTone
from .registry import ControlRegistry, Deferred

logger = logging.getLogger("igris_c_teleop.control")


class ControlLink(Protocol):
    """What the stage needs from the 9102 side (``UplinkControl``)."""

    def set_catalog(self, items: Sequence[ControlItem]) -> None: ...

    def set_status(self, states: Sequence[ControlItemState], *, send: bool = True) -> None: ...

    def take_requests(self) -> list: ...

    def post_result(self, connection: int, result: ControlResultInfo) -> bool: ...


def _shown(states: Sequence[ControlItemState]) -> tuple[ControlItemState, ...]:
    """The states without their ages: what decides whether a status is worth sending now."""

    return tuple(dataclasses.replace(state, age_ms=0) for state in states)


class ControlStage:
    """Answers each request read since the last tick, and every ``status_period_s`` rebuilds the status.

    A request a robot service answers later (:class:`Deferred`) is kept with its connection; its result is sent on
    the first tick after the worker finished it (dropped by the link when that connection has ended meanwhile).

    A rebuilt status is always handed to the link (a new connection starts with it); it is sent to the current one
    when an item's shown state changed or ``keepalive_s`` passed since the last one sent (``age_ms`` alone does not
    count: the headset adds its own elapsed time). Changes of a readout's text are logged.
    """

    def __init__(self, *, status_period_s: float = 0.1, keepalive_s: float = 1.0) -> None:
        self.status_period_s = float(status_period_s)
        self.keepalive_s = float(keepalive_s)
        self._catalog: tuple[ControlItem, ...] | None = None
        self._last_build = -math.inf
        self._last_sent = -math.inf
        self._last_shown: tuple[ControlItemState, ...] | None = None
        self._pending: list[tuple[int, Deferred]] = []
        self.requests = 0
        self.status_sent = 0

    @property
    def pending(self) -> int:
        """Requests handed to a robot service whose result has not been sent yet."""

        return len(self._pending)

    def step(self, link: ControlLink | None, registry: ControlRegistry | None, now: float | None = None) -> None:
        if link is None or registry is None:
            return
        now = time.monotonic() if now is None else now
        if self._catalog is None:
            self._publish_catalog(link, registry)

        for event in link.take_requests():
            request = event.request
            answer = registry.handle(request)
            self.requests += 1
            if isinstance(answer, Deferred):
                self._pending.append((event.connection, answer))
                logger.info(
                    "Control request #%d %s (headset %s) -> sent to the robot",
                    request.request_id,
                    request.item,
                    request.teleop_state.name,
                )
                continue
            self._post(link, event.connection, request, answer)
        if self._pending:
            self._post_finished(link)

        if now - self._last_build < self.status_period_s:
            return
        self._last_build = now
        if registry.catalog() != self._catalog:
            self._publish_catalog(link, registry)
        states = registry.status()
        shown = _shown(states)
        send = shown != self._last_shown or now - self._last_sent >= self.keepalive_s
        link.set_status(states, send=send)
        if send:
            self._log_changes(shown)
            self._last_shown = shown
            self._last_sent = now
            self.status_sent += 1

    def _post(
        self,
        link: ControlLink,
        connection: int,
        request: ControlRequestInfo,
        answer: ControlResultInfo,
        waited_s: float | None = None,
    ) -> None:
        delivered = link.post_result(connection, answer)
        logger.info(
            "Control request #%d %s (headset %s) -> %s%s%s%s",
            request.request_id,
            request.item,
            request.teleop_state.name,
            answer.outcome.name,
            f": {answer.detail}" if answer.detail else "",
            "" if waited_s is None else f" (after {waited_s:.2f} s)",
            "" if delivered else " (not sent: the connection ended)",
        )

    def _post_finished(self, link: ControlLink) -> None:
        waiting = []
        for connection, deferred in self._pending:
            answer = deferred.result()
            if answer is None:
                waiting.append((connection, deferred))
                continue
            self._post(link, connection, deferred.request, answer, time.monotonic() - deferred.started)
        self._pending = waiting

    def _publish_catalog(self, link: ControlLink, registry: ControlRegistry) -> None:
        self._catalog = registry.catalog()
        link.set_catalog(self._catalog)
        logger.info("Control catalog: %s", ", ".join(f"{item.id} ({item.kind.name})" for item in self._catalog))

    def _log_changes(self, shown: tuple[ControlItemState, ...]) -> None:
        before = {state.item: state for state in self._last_shown or ()}
        for state in shown:
            previous = before.get(state.item)
            if previous is not None and (previous.text, previous.tone, previous.valid) == (
                state.text,
                state.tone,
                state.valid,
            ):
                continue
            logger.info(
                "Control status %s: %s%s",
                state.item,
                state.text or "-",
                "" if state.tone is ControlTone.NORMAL else f" ({state.tone.name})",
            )


__all__ = ["ControlLink", "ControlStage"]
