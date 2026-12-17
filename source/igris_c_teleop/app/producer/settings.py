"""The producer's teleop values on the control plane: the SETTINGS page section TELEOP · PC (vr_link 3.2).

WALK SPEED and TURN RATE scale the thumbstick walk command (``ThumbstickWalk``), CONVERGE RATE caps the joint speed
of the convergence ramp (``ConvergeGate``; a running ramp keeps the cap it started with). The values live in those
objects for this producer run only: a restart starts again from the command line. Ranges and steps are the owner's
decision of 2026-12-17; a command-line start value outside them is kept and shown, and the menu then sets only values
of the grid.
"""

from __future__ import annotations

import logging

from ...control.number import NumberEntry, format_number, grid_value
from ...link.messages.control import ControlItem, ControlKind, ControlPage
from ...shaping.converge import ConvergeGate
from ...uplink.walk import ThumbstickWalk

logger = logging.getLogger("igris_c_teleop")

SECTION = "TELEOP · PC"
ITEM_WALK_SPEED = "teleop.walk_speed"
ITEM_TURN_RATE = "teleop.turn_rate"
ITEM_CONVERGE_RATE = "teleop.converge_rate"

ITEMS: tuple[ControlItem, ...] = (
    ControlItem(
        ITEM_WALK_SPEED,
        ControlKind.NUMBER,
        "WALK SPEED",
        page=ControlPage.SETTINGS,
        section=SECTION,
        description="Speed at full left stick · applies while ACTIVE",
        min_value=0.25,
        max_value=1.0,
        step=0.05,
        decimals=2,
        unit="m/s",
    ),
    ControlItem(
        ITEM_TURN_RATE,
        ControlKind.NUMBER,
        "TURN RATE",
        page=ControlPage.SETTINGS,
        section=SECTION,
        description="Turn rate at full right stick · applies while ACTIVE",
        min_value=0.3,
        max_value=1.0,
        step=0.1,
        decimals=1,
        unit="rad/s",
    ),
    ControlItem(
        ITEM_CONVERGE_RATE,
        ControlKind.NUMBER,
        "CONVERGE RATE",
        page=ControlPage.SETTINGS,
        section=SECTION,
        description="Max joint speed at START / RESUME · from the next ramp",
        min_value=0.5,
        max_value=1.5,
        step=0.1,
        decimals=1,
        unit="rad/s",
    ),
)
# The command-line option each value starts from (named in the start-up warning).
OPTIONS = {
    ITEM_WALK_SPEED: "--walk_max_linear",
    ITEM_TURN_RATE: "--walk_max_yaw_rate",
    ITEM_CONVERGE_RATE: "--converge_max_rad_s",
}


def teleop_setting_entries(
    walk: ThumbstickWalk,
    converge: ConvergeGate,
    *,
    walk_off: str = "",
    converge_off: str = "",
) -> list[NumberEntry]:
    """The TELEOP · PC entries on ``walk`` and ``converge``. ``walk_off`` / ``converge_off``: why that output is off
    in this run (empty = on); its items are then unavailable with that reason. A ramp without a rate cap
    (``--converge_max_rad_s 0``) keeps it: 0 is not a value the menu could show or set back."""

    if not converge_off and converge.max_rate <= 0.0:
        converge_off = "no rate cap on the PC (--converge_max_rad_s 0)"
    items = {item.id: item for item in ITEMS}

    def set_linear(value: float) -> None:
        walk.max_linear = value

    def set_yaw_rate(value: float) -> None:
        walk.max_yaw_rate = value

    def set_converge_rate(value: float) -> None:
        converge.max_rate = value

    entries = [
        NumberEntry(items[ITEM_WALK_SPEED], lambda: walk.max_linear, set_linear, unavailable=walk_off),
        NumberEntry(items[ITEM_TURN_RATE], lambda: walk.max_yaw_rate, set_yaw_rate, unavailable=walk_off),
        NumberEntry(items[ITEM_CONVERGE_RATE], lambda: converge.max_rate, set_converge_rate, unavailable=converge_off),
    ]
    for entry in entries:
        if entry.unavailable:
            continue
        item, value = entry.item, entry.value
        if grid_value(item, value) is None:
            logger.warning(
                "%s starts at %s (%s), off the menu's grid %s .. %s in steps of %g: shown as it is, the menu sets "
                "only values of the grid",
                item.label,
                format_number(item, value),
                OPTIONS[item.id],
                format_number(item, item.min_value),
                format_number(item, item.max_value),
                item.step,
            )
    return entries


__all__ = ["ITEMS", "ITEM_CONVERGE_RATE", "ITEM_TURN_RATE", "ITEM_WALK_SPEED", "SECTION", "teleop_setting_entries"]
