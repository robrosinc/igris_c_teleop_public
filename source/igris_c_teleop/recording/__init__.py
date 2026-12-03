"""Teleoperation recording: what the robot publishes over DDS, stored while the operator records.

``cameras`` names the camera streams and holds the selection, ``rows`` builds a state row, ``writer``
stores one recording, ``session`` turns the headset's record toggles into recordings. The process
that runs them is ``app/recorder.py``.
"""

from .cameras import (
    CAMERA_STREAMS,
    DEFAULT_CAMERA_SELECTION,
    NO_CAMERAS,
    CameraSelection,
    CameraStream,
    format_camera_selection,
    parse_camera_selection,
)
from .session import RecorderConfig, RecorderSession
from .writer import SegmentWriter

__all__ = [
    "CAMERA_STREAMS",
    "DEFAULT_CAMERA_SELECTION",
    "NO_CAMERAS",
    "CameraSelection",
    "CameraStream",
    "RecorderConfig",
    "RecorderSession",
    "SegmentWriter",
    "format_camera_selection",
    "parse_camera_selection",
]
