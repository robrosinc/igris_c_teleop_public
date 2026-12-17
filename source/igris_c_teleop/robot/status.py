"""Robot readouts of the control plane (vr_link 3.2): ``robotstate`` and ``pdustate`` as the ROBOT STATUS rows.

Display only: nothing here commands the robot. Rows, in catalog order: ROBOT MODE (on the HUD always), E-STOP (on
the HUD while pressed), POWER, PDU, BATTERY.

Names come from the binding's constants: a mode is its ``ROBOT_STATE_*`` name without the prefix, underscores as
spaces (``WALK_LOW`` -> ``WALK LOW``), so a mode the SDK adds shows under its own name; a value the binding does not
name shows as a number. The robot and the simulator read the same (``RobotState.environment`` is not shown). The
tones (caution / alarm) are drafts for the robot team.

igris_c bridge facts (igris_c 58ac12f4, ``igris_c_bridge/src/dds/dds_manager.cpp``): robotstate at 10 Hz, pdustate
at about 3 Hz, both with the same QoS; ``PduState.battery`` is the PDU's ``battery_percent_``; without robot status
data the bridge publishes defaults (relays off, E-stop released, disconnected, battery 0, not initialized). So while
the PDU reads disconnected, E-STOP, POWER and BATTERY have no value: a released E-stop from the defaults must not
look like one. The controller reports NOT_READY while power, torque or the E-stop blocks it
(``igris_c_controller/src/controller/robotManager.cpp``).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from ..control.registry import NO_READING, Reading, ReadoutEntry
from ..link.messages.control import ControlHud, ControlItem, ControlKind, ControlPage, ControlTone
from .dds.state_readers import PduSample

SECTION = "ROBOT STATUS"
# Older samples count as no value: robotstate comes at 10 Hz and pdustate at about 3 Hz.
STALE_AFTER_S = 2.0
MIDDOT = "·"

ITEM_MODE = "robot.mode"
ITEM_ESTOP = "robot.estop"
ITEM_POWER = "robot.power"
ITEM_PDU = "robot.pdu"
ITEM_BATTERY = "robot.battery"

ITEMS: tuple[ControlItem, ...] = (
    ControlItem(
        ITEM_MODE,
        ControlKind.READOUT,
        "ROBOT MODE",
        page=ControlPage.ROBOT,
        section=SECTION,
        description="Control mode the robot reports (robotstate).",
        hud=ControlHud.ALWAYS,
    ),
    ControlItem(
        ITEM_ESTOP,
        ControlKind.READOUT,
        "E-STOP",
        page=ControlPage.ROBOT,
        section=SECTION,
        description="Emergency stop switch (pdustate).",
        hud=ControlHud.WHEN_ALARM,
    ),
    ControlItem(
        ITEM_POWER,
        ControlKind.READOUT,
        "POWER",
        page=ControlPage.ROBOT,
        section=SECTION,
        description="Body and leg power relays (pdustate).",
    ),
    ControlItem(
        ITEM_PDU,
        ControlKind.READOUT,
        "PDU",
        page=ControlPage.ROBOT,
        section=SECTION,
        description="Power distribution unit: link and initialization (pdustate).",
    ),
    ControlItem(
        ITEM_BATTERY,
        ControlKind.READOUT,
        "BATTERY",
        page=ControlPage.ROBOT,
        section=SECTION,
        description="Battery charge (pdustate).",
    ),
)

_MODE_PREFIX = "ROBOT_STATE_"
_CAUTION_MODES = ("ROBOT_STATE_NOT_READY", "ROBOT_STATE_STOP")
# PduState.pdu_init_state values; listed by name because PduInitCmd's constants share their numbers.
_INIT_STATES = ("PDU_NOT_INITIALIZED", "PDU_INITIALIZED", "MOTOR_INITIALIZED", "BOTH_INITIALIZED")
_REQUIRED = (
    "ESTOP_PRESSED",
    "ESTOP_RELEASED",
    "RELAY_ON",
    "RELAY_OFF",
    "PDU_CONNECTED",
    *_CAUTION_MODES,
    *_INIT_STATES,
)


def _spaced(name: str) -> str:
    return name.replace("_", " ")


@dataclass(frozen=True)
class RobotStatusNames:
    """The binding's values and names the rows need (:func:`names_from_sdk`)."""

    modes: Mapping[int, str]
    caution_modes: frozenset[int]
    estop_pressed: int
    estop_released: int
    relay_on: int
    relay_off: int
    pdu_connected: int
    init_states: Mapping[int, str]
    init_complete: int


def names_from_sdk(sdk) -> RobotStatusNames:
    """Read the names from the binding; exits when it lacks one."""

    missing = [name for name in _REQUIRED if getattr(sdk, name, None) is None]
    if missing:
        raise SystemExit(f"igris_c_sdk has no {', '.join(missing)}; binding version mismatch.")
    modes = {
        int(getattr(sdk, name)): _spaced(name[len(_MODE_PREFIX) :])
        for name in sorted(dir(sdk))
        if name.startswith(_MODE_PREFIX) and isinstance(getattr(sdk, name), int)
    }
    return RobotStatusNames(
        modes=modes,
        caution_modes=frozenset(int(getattr(sdk, name)) for name in _CAUTION_MODES),
        estop_pressed=int(sdk.ESTOP_PRESSED),
        estop_released=int(sdk.ESTOP_RELEASED),
        relay_on=int(sdk.RELAY_ON),
        relay_off=int(sdk.RELAY_OFF),
        pdu_connected=int(sdk.PDU_CONNECTED),
        init_states={int(getattr(sdk, name)): _spaced(name) for name in _INIT_STATES},
        init_complete=int(sdk.BOTH_INITIALIZED),
    )


ModeSample = tuple[int, int, float]  # (state, environment, age_s)
PduReading = tuple[PduSample, float]  # (sample, age_s)


def mode_reading(sample: ModeSample | None, names: RobotStatusNames) -> Reading:
    if sample is None:
        return NO_READING
    state, _environment, age = sample
    if age > STALE_AFTER_S:
        return Reading("-", valid=False, age_s=age)
    name = names.modes.get(state)
    text = name if name is not None else f"STATE {state}"
    tone = ControlTone.CAUTION if name is None or state in names.caution_modes else ControlTone.NORMAL
    return Reading(text, tone, age_s=age)


def _pdu_connected(sample: PduReading | None, names: RobotStatusNames) -> tuple[PduSample, float] | Reading:
    """The sample when it is fresh and the PDU is connected, else the reading to show instead."""

    if sample is None:
        return NO_READING
    pdu, age = sample
    if age > STALE_AFTER_S or pdu.connect != names.pdu_connected:
        return Reading("-", valid=False, age_s=age)
    return pdu, age


def estop_reading(sample: PduReading | None, names: RobotStatusNames) -> Reading:
    connected = _pdu_connected(sample, names)
    if isinstance(connected, Reading):
        return connected
    pdu, age = connected
    if pdu.estop == names.estop_pressed:
        return Reading("PRESSED", ControlTone.ALARM, age_s=age)
    if pdu.estop == names.estop_released:
        return Reading("RELEASED", age_s=age)
    return Reading(f"UNKNOWN ({pdu.estop})", ControlTone.CAUTION, age_s=age)


def power_reading(sample: PduReading | None, names: RobotStatusNames) -> Reading:
    connected = _pdu_connected(sample, names)
    if isinstance(connected, Reading):
        return connected
    pdu, age = connected

    def relay(value: int) -> str:
        if value == names.relay_on:
            return "ON"
        if value == names.relay_off:
            return "OFF"
        return str(value)

    text = f"BODY {relay(pdu.body_power)} {MIDDOT} LEGS {relay(pdu.legs_power)}"
    all_on = pdu.body_power == names.relay_on and pdu.legs_power == names.relay_on
    return Reading(text, ControlTone.NORMAL if all_on else ControlTone.CAUTION, age_s=age)


def pdu_reading(sample: PduReading | None, names: RobotStatusNames) -> Reading:
    if sample is None:
        return NO_READING
    pdu, age = sample
    if age > STALE_AFTER_S:
        return Reading("-", valid=False, age_s=age)
    if pdu.connect != names.pdu_connected:
        return Reading("DISCONNECTED", ControlTone.ALARM, age_s=age)
    init = names.init_states.get(pdu.pdu_init_state, f"INIT STATE {pdu.pdu_init_state}")
    tone = ControlTone.NORMAL if pdu.pdu_init_state == names.init_complete else ControlTone.CAUTION
    return Reading(f"CONNECTED {MIDDOT} {init}", tone, age_s=age)


def battery_reading(sample: PduReading | None, names: RobotStatusNames) -> Reading:
    connected = _pdu_connected(sample, names)
    if isinstance(connected, Reading):
        return connected
    pdu, age = connected
    if not math.isfinite(pdu.battery):
        return Reading("-", valid=False, age_s=age)
    return Reading(f"{pdu.battery:.0f} %", age_s=age)


def robot_status_entries(
    mode: Callable[[], ModeSample | None],
    pdu: Callable[[], PduReading | None],
    names: RobotStatusNames,
) -> list[ReadoutEntry]:
    """The ROBOT STATUS rows reading ``mode()`` (``RobotModeSubscriber.latest_status``) and ``pdu()``
    (``PduStateSubscriber.latest``)."""

    readers = {
        ITEM_MODE: lambda: mode_reading(mode(), names),
        ITEM_ESTOP: lambda: estop_reading(pdu(), names),
        ITEM_POWER: lambda: power_reading(pdu(), names),
        ITEM_PDU: lambda: pdu_reading(pdu(), names),
        ITEM_BATTERY: lambda: battery_reading(pdu(), names),
    }
    return [ReadoutEntry(item, readers[item.id]) for item in ITEMS]


__all__ = [
    "ITEMS",
    "SECTION",
    "STALE_AFTER_S",
    "RobotStatusNames",
    "battery_reading",
    "estop_reading",
    "mode_reading",
    "names_from_sdk",
    "pdu_reading",
    "power_reading",
    "robot_status_entries",
]
