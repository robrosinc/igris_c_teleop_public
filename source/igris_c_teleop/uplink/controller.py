"""Controller button edge detection: one-shot events from the uplink controller state.

Right B -> ``teleop_start``, right thumbstick click -> ``stop``, left thumbstick click
-> ``go_home``. What each event requests from the robot is ``robot.modes.EVENT_TO_CONTROL_MODE``.
"""

from __future__ import annotations

from ..link.types import VRInputState

BUTTON_PRESSED_THRESHOLD = 0.5  # uplink buttons are floats (0/1 on current senders)

EVENT_NAMES: tuple[str, ...] = ("teleop_start", "stop", "go_home")


def _pressed(value: float) -> bool:
    return float(value) > BUTTON_PRESSED_THRESHOLD


class ControllerEvents:
    """Rising-edge detector turning the uplink controller state into one-shot events.

    Right B -> ``teleop_start``, right thumbstick click -> ``stop``, left
    thumbstick click -> ``go_home``, each once per press while the skeleton is
    connected. Nothing fires on connect or disconnect: a lost link must not
    change the robot's control mode without operator intent. With
    ``enabled=False`` edges are still tracked but never reported.
    """

    EVENT_NAMES = EVENT_NAMES

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = bool(enabled)
        self._prev_active = {name: False for name in self.EVENT_NAMES}

    def update(self, connected: bool, state: VRInputState) -> dict[str, bool]:
        active = {
            "teleop_start": connected and _pressed(state.right_input.button_second),
            "stop": connected and _pressed(state.right_input.button_thumbstick),
            "go_home": connected and _pressed(state.left_input.button_thumbstick),
        }
        triggered = {name: True for name, is_active in active.items() if is_active and not self._prev_active[name]}
        self._prev_active = active
        return triggered if self.enabled else {}


class ConnectionSessions:
    """Count headset skeleton (re)connections for the ``vr/controller`` ``session_id``.

    The relayed ``record_toggle_count`` restarts when the headset reconnects.
    Recorders re-seed their parity rule when ``session_id`` changes
    (``link.messages.teleop_dds.RecordToggleTracker``), so each lost ->
    connected transition must produce a new id. Starts at 0 (never connected).
    """

    def __init__(self) -> None:
        self.session_id = 0
        self._connected = False

    def update(self, connected: bool) -> int:
        connected = bool(connected)
        if connected and not self._connected:
            self.session_id += 1
        self._connected = connected
        return self.session_id


__all__ = ["BUTTON_PRESSED_THRESHOLD", "EVENT_NAMES", "ConnectionSessions", "ControllerEvents"]
