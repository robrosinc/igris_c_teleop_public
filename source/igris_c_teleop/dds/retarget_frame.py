"""Versioned whole-body references over the SDK's Joy message.

V2 adds publisher and capture-clock metadata to the frame header. V1 retains
the original layout for existing Isaac consumers. Both carry the same float32
axes and the same active/sequence/body-count/flags button layout.
"""

from __future__ import annotations

from collections.abc import Mapping
import json
import logging
from typing import Any

import numpy as np

from .channel import BODY_JOINT_COUNT, DdsChannel, sdk_type

logger = logging.getLogger("igris_c_teleop.dds")

DEFAULT_RETARGET_TOPIC = "teleop/retarget_frame"
RETARGET_V2_TAG = "igris_c.retarget_frame.v2"
RETARGET_ACTIVE_V2_TAG = "igris_c.retarget_active.v2"
RETARGET_FRAME_TAG = "igris_c.retarget_frame.v1"
RETARGET_ACTIVE_TAG = "igris_c.retarget_active.v1"

FLAG_KEYBODY_POS_LOCAL = 1 << 0
FLAG_ROOT_POS = 1 << 1
FLAG_ROOT_VEL = 1 << 2
FLAG_ROOT_ANGVEL = 1 << 3


def _flat_finite(values: Any, expected: int, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32).reshape(-1)
    if array.shape != (expected,):
        raise ValueError(f"{name} must have {expected} values, got {array.shape}.")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values.")
    return array


def _stamp_fields(stamp: float) -> tuple[int, int]:
    sec = int(stamp)
    nanosec = int(round((stamp - sec) * 1e9))
    if nanosec >= 1_000_000_000:
        sec += 1
        nanosec -= 1_000_000_000
    elif nanosec < 0:
        sec -= 1
        nanosec += 1_000_000_000
    return sec, nanosec


def encode_retarget_frame(
    frame: Mapping[str, Any], *, active: bool = True, seq: int = 0, version: int = 2
) -> tuple[str, list[float], list[int]]:
    """Encode a built contract frame dict into ``(frame_id, axes, buttons)`` for ``sdk.Joy_``."""
    for key in ("dof_pos", "dof_vel", "root_rot", "link_body_list", "keybody_rot_local"):
        if key not in frame:
            raise ValueError(f"frame lacks required key {key!r}.")

    bodies = [str(name) for name in np.asarray(frame["link_body_list"]).reshape(-1)]
    if not 0 < len(bodies) <= 256 or len(set(bodies)) != len(bodies) or any(
        not name or "," in name or ":" in name for name in bodies
    ):
        raise ValueError(f"invalid link_body_list: {bodies!r}.")
    body_count = len(bodies)

    fps = _flat_finite([frame.get("fps", 0.0) or 0.0], 1, "fps")
    dof_pos = _flat_finite(frame["dof_pos"], BODY_JOINT_COUNT, "dof_pos")
    dof_vel = _flat_finite(frame["dof_vel"], BODY_JOINT_COUNT, "dof_vel")
    root_rot = _flat_finite(frame["root_rot"], 4, "root_rot")
    rot_local = _flat_finite(frame["keybody_rot_local"], body_count * 4, "keybody_rot_local")

    chunks = [fps, dof_pos, dof_vel, root_rot, rot_local]
    flags = 0
    for key, bit, width in (
        ("keybody_pos_local", FLAG_KEYBODY_POS_LOCAL, body_count * 3),
        ("root_pos", FLAG_ROOT_POS, 3),
        ("root_vel", FLAG_ROOT_VEL, 3),
        ("root_angvel", FLAG_ROOT_ANGVEL, 3),
    ):
        if frame.get(key) is not None:
            chunks.append(_flat_finite(frame[key], width, key))
            flags |= bit

    if version == 1:
        frame_id = f"{RETARGET_FRAME_TAG}:{','.join(bodies)}"
    elif version == 2:
        meta = frame.get("record_meta")
        if not isinstance(meta, Mapping) or "frame_idx" not in meta or "unix_ms" not in meta:
            raise ValueError("V2 reference requires record_meta frame_idx and unix_ms.")
        header = json.dumps(
            {"link_body_list": bodies, "record_meta": meta},
            separators=(",", ":"), ensure_ascii=True, allow_nan=False,
        )
        frame_id = f"{RETARGET_V2_TAG}:{header}"
        if len(frame_id) > 16384:
            raise ValueError("V2 reference header exceeds 16384 bytes.")
    else:
        raise ValueError(f"unsupported reference version {version}")
    axes = np.concatenate(chunks).tolist()
    buttons = [1 if active else 0, int(seq), body_count, int(flags)]
    return frame_id, axes, buttons


def encode_retarget_active(active: bool, *, seq: int = 0, version: int = 2) -> tuple[str, list[float], list[int]]:
    """Encode an operator active-state transition into ``(frame_id, axes, buttons)`` for ``sdk.Joy_``."""
    tag = RETARGET_ACTIVE_TAG if version == 1 else RETARGET_ACTIVE_V2_TAG
    return tag, [], [1 if active else 0, int(seq)]


def decode_retarget_frame(frame_id: str, axes: list[float], buttons: list[int]) -> dict[str, Any]:
    """Decode a frame for display or inspection. Active-edge samples carry no pose."""
    tag, _, data = frame_id.partition(":")
    if tag == RETARGET_FRAME_TAG:
        metadata = {"link_body_list": data.split(",")}
    elif tag == RETARGET_V2_TAG and len(frame_id) <= 16384:
        metadata = json.loads(data)
        if not isinstance(metadata, dict):
            raise ValueError("Invalid reference metadata.")
    else:
        raise ValueError("Unknown reference frame tag.")

    bodies = metadata.get("link_body_list")
    if not isinstance(bodies, list) or not 0 < len(bodies) <= 256 or any(
        not isinstance(name, str) or not name for name in bodies
    ) or len(set(bodies)) != len(bodies):
        raise ValueError("Invalid reference body list.")
    count = len(bodies)
    if len(buttons) != 4 or buttons[0] not in (0, 1) or buttons[2] != count or not 0 <= buttons[3] <= 15:
        raise ValueError("Invalid reference flags or body count.")

    flags = buttons[3]
    fields = [
        ("dof_pos", (BODY_JOINT_COUNT,)),
        ("dof_vel", (BODY_JOINT_COUNT,)),
        ("root_rot", (4,)),
        ("keybody_rot_local", (count, 4)),
    ]
    for field, bit, shape in (
        ("keybody_pos_local", FLAG_KEYBODY_POS_LOCAL, (count, 3)),
        ("root_pos", FLAG_ROOT_POS, (3,)),
        ("root_vel", FLAG_ROOT_VEL, (3,)),
        ("root_angvel", FLAG_ROOT_ANGVEL, (3,)),
    ):
        if flags & bit:
            fields.append((field, shape))
    values = _flat_finite(axes, 1 + sum(int(np.prod(shape)) for _, shape in fields), "axes")
    offset = 1
    frame = {"fps": float(values[0]), "link_body_list": bodies, "active": bool(buttons[0])}
    if "record_meta" in metadata:
        frame["record_meta"] = metadata["record_meta"]
    for field, shape in fields:
        size = int(np.prod(shape))
        frame[field] = values[offset:offset + size].reshape((1, *shape)).tolist()
        offset += size
    return frame


class RetargetFrameDdsPublisher:
    """Publishes whole-body reference frames and active state."""

    def __init__(self, channel: DdsChannel, topic: str | None = None, *, version: int = 2) -> None:
        if version not in (1, 2):
            raise ValueError(f"unsupported reference version {version}")
        self.version = version
        sdk = channel.sdk
        self._joy_type = sdk_type(sdk, "Joy")
        self._header_type = sdk_type(sdk, "Header")
        self._time_type = sdk_type(sdk, "Time")
        self.topic = DEFAULT_RETARGET_TOPIC if topic is None else str(topic)
        self.resolved_topic = channel.resolve(self.topic)
        qos = sdk.QosProfile.Default() if self.version == 2 else sdk.QosProfile.SensorData()
        if self.version == 2:
            qos.depth = 1
        self._publisher = sdk.JoyPublisher(self.topic, qos)
        if not self._publisher.init():
            raise SystemExit(f"igris_c_sdk JoyPublisher failed to initialize on {self.topic!r}.")
        self._seq = 0
        self.published = 0
        self.active_published = 0
        self.rejected = 0

    def _write(self, frame_id: str, axes: list[float], buttons: list[int], stamp: float) -> bool:
        sec, nanosec = _stamp_fields(stamp)
        when = self._time_type()
        when.sec(sec)
        when.nanosec(nanosec)
        header = self._header_type()
        header.stamp(when)
        header.frame_id(frame_id)
        message = self._joy_type()
        message.header(header)
        message.axes(axes)
        message.buttons(buttons)
        if self._publisher.write(message) is False:
            self.rejected += 1
            return False
        return True

    def publish(self, frame: Mapping[str, Any], *, active: bool = True, stamp: float) -> None:
        self._seq = (self._seq + 1) & 0x7FFFFFFF
        frame_id, axes, buttons = encode_retarget_frame(frame, active=active, seq=self._seq, version=self.version)
        if self._write(frame_id, axes, buttons, stamp):
            self.published += 1
            if self.published == 1:
                logger.info("First DDS retarget frame written on %s (%d axes)", self.resolved_topic, len(axes))

    def publish_active(self, active: bool, *, stamp: float) -> bool:
        frame_id, axes, buttons = encode_retarget_active(active, seq=self._seq, version=self.version)
        written = self._write(frame_id, axes, buttons, stamp)
        self.active_published += int(written)
        return written

    def close(self) -> None:
        try:
            stop = getattr(self._publisher, "stop", None)
            if stop is not None:
                stop()
        except Exception as exc:
            logger.warning("igris_c_sdk JoyPublisher stop failed: %s", exc)


__all__ = [
    "DEFAULT_RETARGET_TOPIC",
    "FLAG_KEYBODY_POS_LOCAL",
    "FLAG_ROOT_ANGVEL",
    "FLAG_ROOT_POS",
    "FLAG_ROOT_VEL",
    "RETARGET_ACTIVE_TAG",
    "RETARGET_FRAME_TAG",
    "RetargetFrameDdsPublisher",
    "decode_retarget_frame",
    "encode_retarget_active",
    "encode_retarget_frame",
]
