"""Camera streams a recording can store, and which of them are selected.

The selection unit is the robot's camera stream (one DDS topic). The frames of a stream are stored
as the robot sent them, so a stream with two cameras in one image (``eyes_stereo``) stays one image.
"""

from __future__ import annotations

import threading
from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class CameraStream:
    name: str  # selection unit and folder of a recording
    topic: str  # bare CompressedImage topic (the SDK channel adds the namespace)
    cameras: tuple[str, ...]  # camera views in one image, left to right
    info_topics: tuple[str, ...]  # bare CameraInfo topic of each camera
    expected_size: tuple[int, int] | None = None  # (width, height) the robot's camera service sends


CAMERA_STREAMS: dict[str, CameraStream] = {
    stream.name: stream
    for stream in (
        CameraStream(
            "eyes_stereo",
            "sensor/eyes_stereo/compressed",
            ("eye_left", "eye_right"),
            ("sensor/eyes_stereo/left/camera_info", "sensor/eyes_stereo/right/camera_info"),
            (1280, 480),
        ),
        CameraStream(
            "left_hand", "sensor/left_hand/compressed", ("hand_left",), ("sensor/left_hand/camera_info",), (640, 480)
        ),
        CameraStream(
            "right_hand",
            "sensor/right_hand/compressed",
            ("hand_right",),
            ("sensor/right_hand/camera_info",),
            (640, 480),
        ),
        CameraStream("d435_color", "sensor/d435_color/compressed", ("head_rgb",), ("sensor/d435_color/camera_info",)),
    )
}
DEFAULT_CAMERA_SELECTION: tuple[str, ...] = ("eyes_stereo", "left_hand", "right_hand")
NO_CAMERAS = "none"


def check_camera_selection(streams: Iterable[str]) -> tuple[str, ...]:
    """The selection as a tuple; ValueError names an unknown or repeated stream."""

    selection = tuple(str(name) for name in streams)
    unknown = [name for name in selection if name not in CAMERA_STREAMS]
    if unknown:
        raise ValueError(
            f"unknown camera stream {unknown[0]!r}; expected one of {sorted(CAMERA_STREAMS)} or {NO_CAMERAS!r}"
        )
    if len(set(selection)) != len(selection):
        raise ValueError(f"a camera stream is named twice: {list(selection)}")
    return selection


def parse_camera_selection(text: str) -> tuple[str, ...]:
    """``"eyes_stereo,left_hand"`` -> stream names; ``"none"`` -> no camera."""

    names = [part.strip() for part in str(text).split(",") if part.strip()]
    if not names:
        raise ValueError(f"no camera stream given; use {NO_CAMERAS!r} to record without images")
    if names == [NO_CAMERAS]:
        return ()
    return check_camera_selection(names)


def format_camera_selection(selection: Iterable[str]) -> str:
    return ",".join(selection) or NO_CAMERAS


class CameraSelection:
    """Selected streams, plus a requested change that waits until no recording is open.

    ``request`` may be called from any thread (a later settings source); ``apply_pending`` is called
    by the recording loop while no recording is open, so a recording never changes its cameras.
    """

    def __init__(self, initial: Iterable[str] = DEFAULT_CAMERA_SELECTION) -> None:
        self._active = check_camera_selection(initial)
        self._pending: tuple[str, ...] | None = None
        self._lock = threading.Lock()

    @property
    def active(self) -> tuple[str, ...]:
        return self._active

    @property
    def pending(self) -> tuple[str, ...] | None:
        with self._lock:
            return self._pending

    def request(self, streams: Iterable[str]) -> tuple[str, ...]:
        selection = check_camera_selection(streams)
        with self._lock:
            self._pending = selection
        return selection

    def apply_pending(self) -> bool:
        """Make the requested selection the active one; True when the active selection changed."""

        with self._lock:
            pending, self._pending = self._pending, None
        if pending is None or pending == self._active:
            return False
        self._active = pending
        return True


__all__ = [
    "CAMERA_STREAMS",
    "DEFAULT_CAMERA_SELECTION",
    "NO_CAMERAS",
    "CameraSelection",
    "CameraStream",
    "check_camera_selection",
    "format_camera_selection",
    "parse_camera_selection",
]
