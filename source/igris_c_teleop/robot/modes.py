"""igris_c control modes: what a controller event requests, and which robot states follow the reference.

``EVENT_TO_CONTROL_MODE`` maps the events of ``uplink.controller.ControllerEvents`` to the
``ControlModeCommandType`` constant (and preset id) that ``dds.control_mode.ControlModeClient``
sends: right B -> low-level joint control (``CONTROL_MODE_CMD_LOW_LEVEL_JOINT_CONTROL``: the
inference node's lowcmd drives the joints), right thumbstick click -> joint position hold, left
thumbstick click -> motion preset ``HOME``. These requests switch the real robot's control mode.

``low_level_modes_from_sdk`` gives the ``RobotState.state()`` values of the low-level modes
(``ROBOT_STATE_LOW`` / ``ROBOT_STATE_WALK_LOW``), read from the binding; entry into one of them
from any other mode triggers the convergence ramp (``shaping.converge.ConvergeGate.low_level_modes``).
"""

from __future__ import annotations

# event name -> (igris_c_sdk ControlModeCommandType constant name, preset_id)
EVENT_TO_CONTROL_MODE: dict[str, tuple[str, str]] = {
    "teleop_start": ("CONTROL_MODE_CMD_LOW_LEVEL_JOINT_CONTROL", ""),
    "stop": ("CONTROL_MODE_CMD_JOINT_POSITION_HOLD", ""),
    "go_home": ("CONTROL_MODE_CMD_MOTION_PRESET", "HOME"),
}

LOW_LEVEL_MODE_STATE_NAMES: tuple[str, ...] = ("ROBOT_STATE_LOW", "ROBOT_STATE_WALK_LOW")
# Mirrors ROBOT_STATE_LOW / ROBOT_STATE_WALK_LOW of the pinned SDK; used when the binding lacks the constants.
DEFAULT_LOW_LEVEL_MODES: frozenset[int] = frozenset({3, 6})


def low_level_modes_from_sdk(sdk) -> frozenset[int]:
    """The trigger mode set from the binding's constants (the pinned values when it has none)."""

    modes = set()
    for name in LOW_LEVEL_MODE_STATE_NAMES:
        value = getattr(sdk, name, None)
        if value is not None:
            modes.add(int(value))
    return frozenset(modes) if modes else DEFAULT_LOW_LEVEL_MODES


__all__ = ["DEFAULT_LOW_LEVEL_MODES", "EVENT_TO_CONTROL_MODE", "LOW_LEVEL_MODE_STATE_NAMES", "low_level_modes_from_sdk"]
