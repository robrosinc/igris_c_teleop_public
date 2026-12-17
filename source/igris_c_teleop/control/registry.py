"""Control items in catalog order: their description, their state, and the answer to a request.

An entry is one item of the catalog (``ControlItem``) with two operations: its current state for ``ControlStatus``
and its answer to a request. :class:`ControlRegistry` answers every request with exactly one result, also for an
unknown item and when an entry fails. Readouts (:class:`ReadoutEntry`) show a value and refuse every request; commands
(``command``) and settings (``number``) are further entry types. An answer that a robot service gives later is a
:class:`Deferred`: the entry hands it to the worker that calls the service, and the stage sends the result once the
worker has finished it.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

from ..link.messages.control import (
    ControlItem,
    ControlItemState,
    ControlKind,
    ControlOutcome,
    ControlRequestInfo,
    ControlResultInfo,
    ControlTone,
)

logger = logging.getLogger("igris_c_teleop.control")


@dataclass(frozen=True)
class Reading:
    """A readout's value. ``valid`` false: no current value, ``text`` is shown instead (normally "-"); ``age_s``:
    age of the source sample, None when there never was one."""

    text: str
    tone: ControlTone = ControlTone.NORMAL
    valid: bool = True
    age_s: float | None = None


NO_READING = Reading("-", valid=False)


def result(request: ControlRequestInfo, outcome: ControlOutcome, detail: str = "", code: int = 0) -> ControlResultInfo:
    """The answer to ``request``."""

    return ControlResultInfo(request.request_id, request.item, outcome, code=code, detail=detail)


class Deferred:
    """The answer to ``request`` that a worker thread gives later; :meth:`finish` once, :meth:`result` from any
    thread (None until then). ``started`` is the local monotonic time the request was handed on."""

    def __init__(self, request: ControlRequestInfo) -> None:
        self.request = request
        self.started = time.monotonic()
        self._result: ControlResultInfo | None = None
        self._done = threading.Event()

    def finish(self, answer: ControlResultInfo) -> None:
        if self._done.is_set():
            raise RuntimeError(f"control request #{self.request.request_id} answered twice")
        self._result = answer
        self._done.set()

    def result(self) -> ControlResultInfo | None:
        return self._result if self._done.is_set() else None


class ControlEntry(Protocol):
    """One catalog item: its description, its state now, and its answer to a request (now, or later through a
    :class:`Deferred`)."""

    @property
    def item(self) -> ControlItem: ...

    def state(self) -> ControlItemState: ...

    def handle(self, request: ControlRequestInfo) -> ControlResultInfo | Deferred: ...


def _age_ms(age_s: float | None) -> int:
    if age_s is None or not math.isfinite(age_s):
        return 0
    return max(0, round(1000.0 * age_s))


class ReadoutEntry:
    """A ``READOUT`` item whose value ``read()`` gives; it takes no request."""

    def __init__(self, item: ControlItem, read: Callable[[], Reading]) -> None:
        if item.kind is not ControlKind.READOUT:
            raise ValueError(f"control item {item.id!r} is a {item.kind.name}, not a READOUT")
        self._item = item
        self._read = read
        self.read_errors = 0

    @property
    def item(self) -> ControlItem:
        return self._item

    def state(self) -> ControlItemState:
        try:
            reading = self._read()
        except Exception:
            self.read_errors += 1
            if self.read_errors in (1, 10, 100) or self.read_errors % 1000 == 0:
                logger.warning("Readout %s failed (%d so far)", self._item.id, self.read_errors, exc_info=True)
            reading = NO_READING
        return ControlItemState(
            item=self._item.id,
            available=True,
            valid=reading.valid,
            age_ms=_age_ms(reading.age_s),
            text=reading.text,
            tone=reading.tone,
        )

    def handle(self, request: ControlRequestInfo) -> ControlResultInfo:
        return result(request, ControlOutcome.REJECTED, f"{self._item.label} is a readout: it takes no request")


class ControlRegistry:
    """The entries in catalog order; every request gets exactly one result."""

    def __init__(self, entries: Sequence[ControlEntry]) -> None:
        self._entries = tuple(entries)
        ids = [entry.item.id for entry in self._entries]
        if len(set(ids)) != len(ids):
            raise ValueError(f"control item ids are not unique: {ids}")
        self._by_id = {entry.item.id: entry for entry in self._entries}

    def __len__(self) -> int:
        return len(self._entries)

    def catalog(self) -> tuple[ControlItem, ...]:
        return tuple(entry.item for entry in self._entries)

    def status(self) -> tuple[ControlItemState, ...]:
        return tuple(entry.state() for entry in self._entries)

    def handle(self, request: ControlRequestInfo) -> ControlResultInfo | Deferred:
        entry = self._by_id.get(request.item)
        if entry is None:
            return result(request, ControlOutcome.REJECTED, f"unknown item {request.item!r}")
        try:
            return entry.handle(request)
        except Exception as error:
            logger.exception("Control request #%d for %s failed", request.request_id, request.item)
            return result(request, ControlOutcome.FAILED, f"error on the PC: {error}")


__all__ = ["NO_READING", "ControlEntry", "ControlRegistry", "Deferred", "Reading", "ReadoutEntry", "result"]
