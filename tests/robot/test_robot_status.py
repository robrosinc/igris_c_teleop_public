"""ROBOT STATUS readouts from robotstate / pdustate: texts, tones, stale samples and the disconnected PDU."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from igris_c_teleop.control.registry import ControlRegistry
from igris_c_teleop.link.messages import ControlHud, ControlKind, ControlTone
from igris_c_teleop.robot.dds.state_readers import PduSample
from igris_c_teleop.robot.status import (
    ITEMS,
    STALE_AFTER_S,
    battery_reading,
    estop_reading,
    mode_reading,
    names_from_sdk,
    pdu_reading,
    power_reading,
    robot_status_entries,
)

MIDDOT = "·"

# igris_c_sdk v2.1.1 wheel values; the PduInitCmd names (PDU_INIT, PDU_AND_MOTOR_INIT) share numbers on purpose.
FAKE_SDK = SimpleNamespace(
    ROBOT_STATE_NOT_READY=0,
    ROBOT_STATE_IDLE=1,
    ROBOT_STATE_STOP=2,
    ROBOT_STATE_LOW=3,
    ROBOT_STATE_WALK_LOW=6,
    ROBOT_STATE_WALK=10,
    ROBOT_ENV_REAL=0,
    ROBOT_ENV_SIM=1,
    ESTOP_RELEASED=0,
    ESTOP_PRESSED=1,
    RELAY_OFF=0,
    RELAY_ON=1,
    PDU_DISCONNECTED=0,
    PDU_CONNECTED=1,
    PDU_NOT_INITIALIZED=0,
    PDU_INITIALIZED=1,
    MOTOR_INITIALIZED=2,
    BOTH_INITIALIZED=3,
    PDU_INIT=1,
    PDU_AND_MOTOR_INIT=3,
)
NAMES = names_from_sdk(FAKE_SDK)
# What the bridge publishes without robot status data.
BRIDGE_DEFAULTS = PduSample(body_power=0, legs_power=0, estop=0, connect=0, battery=0.0, pdu_init_state=0)
HEALTHY = PduSample(body_power=1, legs_power=1, estop=0, connect=1, battery=87.4, pdu_init_state=3)


def test_names_come_from_the_binding():
    assert NAMES.modes[3] == "LOW" and NAMES.modes[6] == "WALK LOW" and NAMES.modes[0] == "NOT READY"
    assert NAMES.init_states == {
        0: "PDU NOT INITIALIZED",
        1: "PDU INITIALIZED",
        2: "MOTOR INITIALIZED",
        3: "BOTH INITIALIZED",
    }
    for name in ("ESTOP_PRESSED", "RELAY_ON", "BOTH_INITIALIZED"):
        with pytest.raises(SystemExit, match=name):
            names_from_sdk(SimpleNamespace(**{k: v for k, v in vars(FAKE_SDK).items() if k != name}))


@pytest.mark.parametrize(
    "sample, text, tone",
    [
        ((3, 0, 0.05), "LOW", ControlTone.NORMAL),
        ((6, 1, 0.05), "WALK LOW", ControlTone.NORMAL),
        ((10, 0, 0.05), "WALK", ControlTone.NORMAL),
        ((2, 0, 0.05), "STOP", ControlTone.CAUTION),
        ((0, 1, 0.05), "NOT READY", ControlTone.CAUTION),
        ((99, 0, 0.05), "STATE 99", ControlTone.CAUTION),
    ],
)
def test_mode(sample, text, tone):
    reading = mode_reading(sample, NAMES)
    assert (reading.text, reading.tone, reading.valid, reading.age_s) == (text, tone, True, 0.05)


def test_no_or_stale_samples_have_no_value():
    for read in (mode_reading, estop_reading, power_reading, pdu_reading, battery_reading):
        assert not read(None, NAMES).valid and read(None, NAMES).age_s is None
    stale = mode_reading((3, 0, STALE_AFTER_S + 0.1), NAMES)
    assert (stale.text, stale.valid, stale.age_s) == ("-", False, STALE_AFTER_S + 0.1)
    stale_pdu = (HEALTHY, STALE_AFTER_S + 0.1)
    for read in (estop_reading, power_reading, pdu_reading, battery_reading):
        assert (read(stale_pdu, NAMES).text, read(stale_pdu, NAMES).valid) == ("-", False)


def test_a_disconnected_pdu_shows_no_estop_power_or_battery():
    sample = (BRIDGE_DEFAULTS, 0.1)
    for read in (estop_reading, power_reading, battery_reading):
        reading = read(sample, NAMES)
        assert (reading.text, reading.valid) == ("-", False), read.__name__
    pdu = pdu_reading(sample, NAMES)
    assert (pdu.text, pdu.tone, pdu.valid) == ("DISCONNECTED", ControlTone.ALARM, True)


def test_connected_pdu_rows():
    sample = (HEALTHY, 0.3)
    assert (estop_reading(sample, NAMES).text, estop_reading(sample, NAMES).tone) == ("RELEASED", ControlTone.NORMAL)
    assert power_reading(sample, NAMES).text == f"BODY ON {MIDDOT} LEGS ON"
    assert power_reading(sample, NAMES).tone is ControlTone.NORMAL
    assert pdu_reading(sample, NAMES).text == f"CONNECTED {MIDDOT} BOTH INITIALIZED"
    assert battery_reading(sample, NAMES).text == "87 %"

    pressed = (PduSample(1, 0, 1, 1, float("nan"), 1), 0.3)
    assert (estop_reading(pressed, NAMES).text, estop_reading(pressed, NAMES).tone) == ("PRESSED", ControlTone.ALARM)
    assert power_reading(pressed, NAMES).text == f"BODY ON {MIDDOT} LEGS OFF"
    assert power_reading(pressed, NAMES).tone is ControlTone.CAUTION
    assert pdu_reading(pressed, NAMES).text == f"CONNECTED {MIDDOT} PDU INITIALIZED"
    assert pdu_reading(pressed, NAMES).tone is ControlTone.CAUTION
    assert not battery_reading(pressed, NAMES).valid


def test_rows_in_catalog_order():
    assert [item.id for item in ITEMS] == ["robot.mode", "robot.estop", "robot.power", "robot.pdu", "robot.battery"]
    assert [item.label for item in ITEMS] == ["ROBOT MODE", "E-STOP", "POWER", "PDU", "BATTERY"]
    assert all(item.kind is ControlKind.READOUT and item.section == "ROBOT STATUS" for item in ITEMS)
    assert [item.hud for item in ITEMS[:2]] == [ControlHud.ALWAYS, ControlHud.WHEN_ALARM]
    registry = ControlRegistry(robot_status_entries(lambda: (6, 1, 0.01), lambda: (HEALTHY, 0.2), NAMES))
    assert [state.text for state in registry.status()] == [
        "WALK LOW",
        "RELEASED",
        f"BODY ON {MIDDOT} LEGS ON",
        f"CONNECTED {MIDDOT} BOTH INITIALIZED",
        "87 %",
    ]


def test_names_from_the_installed_binding():
    from igris_c_teleop.robot.sdk import import_sdk

    try:
        sdk = import_sdk()
    except ImportError as exc:
        pytest.skip(f"no igris_c_sdk: {exc}")
    names = names_from_sdk(sdk)
    assert names.modes[int(sdk.ROBOT_STATE_LOW)] == "LOW"
    assert names.modes[int(sdk.ROBOT_STATE_WALK_LOW)] == "WALK LOW"
    assert names.init_complete == int(sdk.BOTH_INITIALIZED)
