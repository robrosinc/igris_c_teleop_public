"""The igris_c camera streams a recording can store, and the default selection.

One entry per camera stream of the robot (one DDS ``CompressedImage`` topic): the bare topic, the
camera views in one image (left to right), their ``CameraInfo`` topics and the size the robot's
camera service sends.
"""

from __future__ import annotations

from ...recording.cameras import CameraStream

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

__all__ = ["CAMERA_STREAMS", "DEFAULT_CAMERA_SELECTION"]
