"""``VideoFrame``: one H.264 Annex-B access unit of one video stream (SBS stereo or head RGB)."""

from __future__ import annotations

import enum
from dataclasses import dataclass

import flatbuffers
import vr_link_downlink_generated as _fb

from .downlink import DownlinkKind, DownlinkPacket, finish_downlink


class VideoStream(enum.IntEnum):
    """``VideoFrame.stream`` (values are the generated ``VideoStream`` enum).

    Each stream is an independent H.264 sequence with its own key frames; a
    receiver keeps one decoder per stream.
    """

    EYES_STEREO = _fb.VideoStream.EyesStereo  # side-by-side eyes, left eye in the left half
    HEAD_RGB = _fb.VideoStream.HeadRgb  # head colour camera (D435), no State record attached


@dataclass(frozen=True)
class VideoFrameMsg:
    width: int
    height: int
    is_key: bool
    data: bytes
    stream_id: VideoStream = VideoStream.EYES_STEREO


def build_video_frame_payload(
    access_unit: bytes,
    *,
    is_key: bool,
    width: int,
    height: int,
    seq: int,
    wall_ns: int,
    sim_ns: int = 0,
    stream_id: int = VideoStream.EYES_STEREO,
) -> bytes:
    if width <= 0 or height <= 0:
        raise ValueError("video frame size must be positive")
    if not access_unit:
        raise ValueError("empty access unit")
    stream = VideoStream(int(stream_id))  # ValueError on an unknown stream
    builder = flatbuffers.Builder(len(access_unit) + 128)
    data = builder.CreateByteVector(access_unit)
    _fb.VideoFrameStart(builder)
    _fb.VideoFrameAddStream(builder, int(stream))
    _fb.VideoFrameAddWidth(builder, int(width))
    _fb.VideoFrameAddHeight(builder, int(height))
    _fb.VideoFrameAddIsKey(builder, bool(is_key))
    _fb.VideoFrameAddData(builder, data)
    body = _fb.VideoFrameEnd(builder)
    return finish_downlink(builder, body, _fb.Message.VideoFrame, seq=seq, wall_ns=wall_ns, sim_ns=sim_ns)


def decode_video_frame(packet: DownlinkPacket) -> VideoFrameMsg:
    frame = packet.body(DownlinkKind.VIDEO_FRAME, _fb.VideoFrame)
    data = frame.DataAsNumpy().tobytes() if frame.DataLength() else b""
    try:
        stream = VideoStream(int(frame.Stream()))
    except ValueError:
        stream = VideoStream.EYES_STEREO  # a newer sender's stream; treat as the primary one
    return VideoFrameMsg(frame.Width(), frame.Height(), bool(frame.IsKey()), data, stream)
