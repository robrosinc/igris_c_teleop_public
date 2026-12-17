"""igris_c control modes (``igris_c_teleop.robot.modes``): button events and the low-level trigger modes."""

import types

from igris_c_teleop.robot.modes import (
    DEFAULT_LOW_LEVEL_MODES,
    EVENT_TO_CONTROL_MODE,
    low_level_modes_from_sdk,
)
from igris_c_teleop.uplink.controller import EVENT_NAMES


def test_every_controller_event_has_a_control_mode():
    assert set(EVENT_TO_CONTROL_MODE) == set(EVENT_NAMES)
    # Right B keeps requesting low-level joint control (the inference node's lowcmd drives the joints).
    assert EVENT_TO_CONTROL_MODE["teleop_start"] == ("CONTROL_MODE_CMD_LOW_LEVEL_JOINT_CONTROL", "")
    assert EVENT_TO_CONTROL_MODE["stop"] == ("CONTROL_MODE_CMD_JOINT_POSITION_HOLD", "")
    assert EVENT_TO_CONTROL_MODE["go_home"] == ("CONTROL_MODE_CMD_MOTION_PRESET", "HOME")


def test_low_level_modes_come_from_the_binding():
    sdk = types.SimpleNamespace(ROBOT_STATE_LOW=30, ROBOT_STATE_WALK_LOW=60)
    assert low_level_modes_from_sdk(sdk) == frozenset({30, 60})
    assert low_level_modes_from_sdk(types.SimpleNamespace()) == DEFAULT_LOW_LEVEL_MODES == frozenset({3, 6})
