"""Right thumbstick -> an absolute HWC hip height target in meters."""

from __future__ import annotations

import math
import time

from vr_link.types import VRInputState

from .source_timing import SourceTimeline

DEFAULT_HEIGHT_RATE = 0.20        # m/s while the stick is held at full vertical deflection
DEFAULT_FULL_DEFLECTION = 0.95    # normalized Y threshold
MIN_HIP_HEIGHT = 0.36  # m above the sole plane
MAX_HIP_HEIGHT = 0.76
DEFAULT_INITIAL_HEIGHT = MAX_HIP_HEIGHT
MAX_SAMPLE_GAP_S = 0.15


class ThumbstickHeight:
    """Integrate fresh stick samples from a nominal height target."""

    def __init__(
        self,
        *,
        rate: float = DEFAULT_HEIGHT_RATE,
        full_deflection: float = DEFAULT_FULL_DEFLECTION,
        initial_height: float = DEFAULT_INITIAL_HEIGHT,
    ) -> None:
        if not math.isfinite(rate) or rate <= 0.0:
            raise ValueError("height rate must be finite and positive")
        if not 0.0 < full_deflection <= 1.0:
            raise ValueError("full deflection must be in (0, 1]")
        if not MIN_HIP_HEIGHT <= initial_height <= MAX_HIP_HEIGHT:
            raise ValueError(f"initial hip height must be in [{MIN_HIP_HEIGHT}, {MAX_HIP_HEIGHT}] m")
        self.rate = rate
        self.full_deflection = full_deflection
        self._height = initial_height
        self._previous: tuple[float, int, int] | None = None
        self._timeline = SourceTimeline()

    def _direction(self, stick: tuple[float, float], walk_deadzone: float) -> int:
        x, y = stick
        if not math.isfinite(x) or not math.isfinite(y):
            return 0
        if abs(x) > walk_deadzone or abs(y) <= abs(x) or abs(y) < self.full_deflection:
            return 0
        return 1 if y > 0.0 else -1

    def step(
        self,
        state: VRInputState,
        active: bool,
        *,
        walking_requested: bool,
        walk_deadzone: float,
    ) -> float | None:
        """Return a new height target for a fresh sample during a held jog."""
        direction = 0
        if active and not walking_requested:
            direction = self._direction(state.right_input.thumbstick, walk_deadzone)
        if not direction:
            self._previous = None
            self._timeline.reset()
            return None

        tick = self._timeline.update(getattr(state, "source_timestamp_ns", 0))
        if not tick.fresh:
            return None
        stamp = time.monotonic() if tick.source_ns is None else tick.source_ns * 1e-9
        previous = self._previous
        self._previous = (stamp, tick.segment, direction)
        if previous is None:
            return None
        previous_stamp, previous_segment, previous_direction = previous
        if tick.segment != previous_segment or direction != previous_direction:
            return None
        dt = stamp - previous_stamp
        if not 0.0 < dt <= MAX_SAMPLE_GAP_S:
            return None
        self._height = min(MAX_HIP_HEIGHT, max(MIN_HIP_HEIGHT, self._height + self.rate * direction * dt))
        return self._height
