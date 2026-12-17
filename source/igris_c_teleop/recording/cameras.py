"""Camera streams a recording can store, and which of them are selected.

The selection unit is the robot's camera stream (one DDS topic). The frames of a stream are stored
as the robot sent them, so a stream with two cameras in one image (``eyes_stereo``) stays one image.
The table of the robot's streams is not here: it is passed in (``robot.recording.cameras.CAMERA_STREAMS``).
"""

from __future__ import annotations

import threading
from collections.abc import Iterable, Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class CameraStream:
    name: str  # selection unit and folder of a recording
    topic: str  # bare CompressedImage topic (the SDK channel adds the namespace)
    cameras: tuple[str, ...]  # camera views in one image, left to right
    info_topics: tuple[str, ...]  # bare CameraInfo topic of each camera
    expected_size: tuple[int, int] | None = None  # (width, height) the robot's camera service sends


NO_CAMERAS = "none"


def check_camera_selection(streams: Iterable[str], table: Mapping[str, CameraStream]) -> tuple[str, ...]:
    """The selection as a tuple; ValueError names a stream ``table`` lacks or a repeated one."""

    selection = tuple(str(name) for name in streams)
    unknown = [name for name in selection if name not in table]
    if unknown:
        raise ValueError(f"unknown camera stream {unknown[0]!r}; expected one of {sorted(table)} or {NO_CAMERAS!r}")
    if len(set(selection)) != len(selection):
        raise ValueError(f"a camera stream is named twice: {list(selection)}")
    return selection


def parse_camera_selection(text: str, table: Mapping[str, CameraStream]) -> tuple[str, ...]:
    """``"eyes_stereo,left_hand"`` -> stream names of ``table``; ``"none"`` -> no camera."""

    names = [part.strip() for part in str(text).split(",") if part.strip()]
    if not names:
        raise ValueError(f"no camera stream given; use {NO_CAMERAS!r} to record without images")
    if names == [NO_CAMERAS]:
        return ()
    return check_camera_selection(names, table)


def format_camera_selection(selection: Iterable[str]) -> str:
    return ",".join(selection) or NO_CAMERAS


class CameraSelection:
    """Selected streams of ``table``, plus a requested change that waits until no recording is open.

    ``request`` may be called from any thread (a later settings source); ``apply_pending`` is called
    by the recording loop while no recording is open, so a recording never changes its cameras.
    """

    def __init__(self, initial: Iterable[str], *, table: Mapping[str, CameraStream]) -> None:
        self._table = dict(table)
        self._active = check_camera_selection(initial, self._table)
        self._pending: tuple[str, ...] | None = None
        self._lock = threading.Lock()

    @property
    def active(self) -> tuple[str, ...]:
        return self._active

    @property
    def pending(self) -> tuple[str, ...] | None:
        with self._lock:
            return self._pending

    def streams(self) -> list[CameraStream]:
        """The active selection's table entries, in selection order."""

        return [self._table[name] for name in self._active]

    def request(self, streams: Iterable[str]) -> tuple[str, ...]:
        selection = check_camera_selection(streams, self._table)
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
    "NO_CAMERAS",
    "CameraSelection",
    "CameraStream",
    "check_camera_selection",
    "format_camera_selection",
    "parse_camera_selection",
]
