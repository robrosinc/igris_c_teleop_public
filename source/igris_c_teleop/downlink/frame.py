"""Camera frames feeding the video pump: the frame type and the source interface.

Frames come from the robot's (or the simulator bridge's) DDS image topic
(``igris_c_teleop.robot.camera``): side-by-side (SBS) stereo, left eye in the LEFT half, the
layout igris_c_camera publishes and the headset renders as-is. The USB camera
and simulator shared-memory sources of vr_link were removed on 2026-12-10.

Importing this module pulls in numpy only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, Protocol

import numpy as np

PixelFormat = Literal["rgb24", "bgr24"]


@dataclass
class Frame:
    """One camera frame.

    ``pixels`` is ``(height, width, 3)`` uint8 in ``pixel_format`` order.
    ``capture_ns`` is CLOCK_REALTIME at acquisition (the DDS header stamp).
    ``sim_ns`` is the simulation time of the frame when the source has one,
    else ``None``; ``index`` increases per frame.
    """

    pixels: np.ndarray
    pixel_format: PixelFormat
    capture_ns: int
    sim_ns: Optional[int]
    index: int

    @property
    def width(self) -> int:
        return int(self.pixels.shape[1])

    @property
    def height(self) -> int:
        return int(self.pixels.shape[0])


class FrameSource(Protocol):
    """What the pump reads frames from."""

    def open(self) -> None: ...

    def close(self) -> None: ...

    def read(self, timeout: float) -> Frame | None: ...


__all__ = ["Frame", "FrameSource", "PixelFormat"]
