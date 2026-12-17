"""``NUMBER`` items: a value the headset steps with - / + on the item's grid, set on the PC when a request passes.

The grid is ``min_value + k * step`` up to ``max_value``, both ends included (vr_link 3.2 README). A request is
accepted only with a value of that grid and only while the headset is in one of the entry's allowed states (by
default Stopped or Paused: the menu is open only then, and a value must not change while the operator walks or the
robot converges). The value itself lives in the object that uses it; the entry reads and writes it through two
callables, so the state sent to the headset is the value in use.

A start value off the grid (from the command line) is shown as it is; only requests are held to the grid.
"""

from __future__ import annotations

import logging
import math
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
from .registry import result

logger = logging.getLogger("igris_c_teleop.control")

SETTLED_STATES: frozenset[TeleopState] = frozenset({TeleopState.STOPPED, TeleopState.PAUSED})
# Grid tolerance in steps: request values are decimal texts parsed on the headset, never exact binary multiples.
_GRID_TOL = 1e-6


def grid_value(item: ControlItem, value: float) -> float | None:
    """``value`` as the grid point of ``item`` it stands for, or None when it is not finite, off the grid or out of
    range. The grid point is computed from ``min_value`` (``0.25 + 10 * 0.05`` = 0.75, not 0.7500000000000001)."""

    if not math.isfinite(value):
        return None
    k = (value - item.min_value) / item.step
    index = round(k)
    if abs(k - index) > _GRID_TOL or index < 0:
        return None
    snapped = round(item.min_value + index * item.step, 9)
    if snapped > item.max_value + _GRID_TOL * item.step:
        return None
    return snapped


def format_number(item: ControlItem, value: float) -> str:
    """The value as the headset shows it: ``decimals`` digits and the unit."""

    return f"{value:.{item.decimals}f} {item.unit}".strip()


class NumberEntry:
    """A ``NUMBER`` item read by ``get()`` and set by ``set(value)``.

    ``unavailable`` (fixed at start, e.g. the output the value scales is off): the state says so with this reason and
    every request is rejected with it. ``allowed_states``: headset states in which a request may change the value.
    """

    def __init__(
        self,
        item: ControlItem,
        get: Callable[[], float],
        set: Callable[[float], None],
        *,
        unavailable: str = "",
        allowed_states: Collection[TeleopState] = SETTLED_STATES,
    ) -> None:
        if item.kind is not ControlKind.NUMBER:
            raise ValueError(f"control item {item.id!r} is a {item.kind.name}, not a NUMBER")
        if not (item.step > 0.0 and item.max_value >= item.min_value and item.decimals >= 0):
            raise ValueError(
                f"control item {item.id!r} has no usable grid ({item.min_value}, {item.max_value}, {item.step})"
            )
        self._item = item
        self._get = get
        self._set = set
        self.unavailable = str(unavailable)
        self.allowed_states = frozenset(allowed_states)

    @property
    def item(self) -> ControlItem:
        return self._item

    @property
    def value(self) -> float:
        return float(self._get())

    def state(self) -> ControlItemState:
        if self.unavailable:
            return ControlItemState(item=self._item.id, available=False, reason=self.unavailable, text="-")
        value = self.value
        return ControlItemState(
            item=self._item.id,
            available=True,
            valid=True,
            text=format_number(self._item, value),
            number=value,
        )

    def handle(self, request: ControlRequestInfo) -> ControlResultInfo:
        item = self._item
        if self.unavailable:
            return result(request, ControlOutcome.REJECTED, self.unavailable)
        if request.teleop_state not in self.allowed_states:
            allowed = " or ".join(sorted(state.name for state in self.allowed_states))
            return result(
                request,
                ControlOutcome.REJECTED,
                f"{item.label} changes only while {allowed}; pause first (headset {request.teleop_state.name})",
            )
        value = grid_value(item, request.number)
        if value is None:
            return result(
                request,
                ControlOutcome.REJECTED,
                f"{request.number:g} is not one of {format_number(item, item.min_value)} .. "
                f"{format_number(item, item.max_value)} in steps of {item.step:g}",
            )
        before = self.value
        if value != before:
            self._set(value)
            logger.info(
                "Control setting %s: %s -> %s (headset %s)",
                item.label,
                format_number(item, before),
                format_number(item, value),
                request.teleop_state.name,
            )
        return result(request, ControlOutcome.ACCEPTED)


__all__ = ["SETTLED_STATES", "NumberEntry", "format_number", "grid_value"]
