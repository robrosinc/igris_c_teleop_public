"""TEMPORARY test wiring of the simulator reset (producer ``--test_sim_reset_on_y``).

To be removed after the reset path is verified with the headset: delete this file and
``tests/test_sim_reset_arm.py`` and the lines marked ``TEMPORARY (reset test)`` in ``app/producer.py``.

Left Y pressed while the headset is Active arms a reset; the request is due once the headset has
been out of Active for ``settle_s``. Two steps because:

* the simulator stand-in refuses a reset while it receives active reference frames (it accepts one
  0.5 s after the last active frame), and
* outside Active the headset re-sends a frozen snapshot, so a press is only visible while Active.

Left Y also realigns the HMD pose in the headset app; that is not changed here.
"""

from __future__ import annotations

import logging

from vr_link.types import VRInputState

from .controller import BUTTON_PRESSED_THRESHOLD

logger = logging.getLogger("igris_c_teleop.uplink")

DEFAULT_SETTLE_S = 0.7  # after the last Active tick; above the stand-in's 0.5 s active window
DEFAULT_EXPIRE_S = 10.0  # an armed reset is dropped when the operator does not pause within this time


class SimResetArm:
    """Left Y while Active arms; ``update`` returns True once, ``settle_s`` after Active ended."""

    def __init__(self, *, settle_s: float = DEFAULT_SETTLE_S, expire_s: float = DEFAULT_EXPIRE_S) -> None:
        if settle_s < 0.0 or expire_s <= 0.0:
            raise ValueError("settle_s must not be negative and expire_s must be positive")
        self.settle_s = float(settle_s)
        self.expire_s = float(expire_s)
        self._was_active = False
        self._prev_pressed = False
        self._armed_at: float | None = None
        self._last_active = 0.0
        self.armed_count = 0
        self.fired = 0
        self.expired = 0
        self.cancelled = 0

    @property
    def armed(self) -> bool:
        return self._armed_at is not None

    def update(self, connected: bool, active: bool, state: VRInputState, now: float) -> bool:
        """One producer tick; True when the armed reset request is due (once per arming)."""

        if not connected:
            # A lost headset is not a pause: nothing is sent.
            if self.armed:
                self._armed_at = None
                self.cancelled += 1
                logger.warning("TEST sim reset: cancelled (headset lost).")
            self._was_active = False
            return False

        if active:
            pressed = float(state.left_input.button_second) > BUTTON_PRESSED_THRESHOLD
            # The first Active tick only seeds the edge detector: the value may be the one frozen at the pause.
            edge = self._was_active and pressed and not self._prev_pressed
            self._prev_pressed = pressed
            self._was_active = True
            self._last_active = now
            if edge:
                self._armed_at = now
                self.armed_count += 1
                logger.warning(
                    "TEST sim reset: armed by left Y; pause (right A) within %.0f s to send it.", self.expire_s
                )
            elif self.armed and now - self._armed_at > self.expire_s:
                self._armed_at = None
                self.expired += 1
                logger.warning("TEST sim reset: expired, no pause within %.0f s.", self.expire_s)
            return False

        self._was_active = False
        if self.armed and now - self._last_active >= self.settle_s:
            self._armed_at = None
            self.fired += 1
            logger.warning("TEST sim reset: paused for %.1f s, sending the request.", self.settle_s)
            return True
        return False


__all__ = ["DEFAULT_EXPIRE_S", "DEFAULT_SETTLE_S", "SimResetArm"]
