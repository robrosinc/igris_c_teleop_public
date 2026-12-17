"""Teleoperation recording: what the robot publishes over DDS, stored while the operator records.

``cameras`` describes a camera stream and holds the selection, ``writer`` stores one recording,
``session`` turns the headset's record toggles into recordings. No robot facts here: the robot's camera
table and its state row come from ``robot.recording``. The process that runs them is ``app/recorder.py``.
"""

from .cameras import (
    NO_CAMERAS,
    CameraSelection,
    CameraStream,
    format_camera_selection,
    parse_camera_selection,
)
from .session import RecorderConfig, RecorderSession
from .writer import SegmentWriter

__all__ = [
    "NO_CAMERAS",
    "CameraSelection",
    "CameraStream",
    "RecorderConfig",
    "RecorderSession",
    "SegmentWriter",
    "format_camera_selection",
    "parse_camera_selection",
]
