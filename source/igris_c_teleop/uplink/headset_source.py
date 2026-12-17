"""Headset input sources: the live uplink device and a recording replay.

A recording is the byte stream of the uplink connection (port 9102) saved to
a file: framed ``robros.vr.uplink.Packet`` records of vr_link protocol 3.
Recordings of protocol 2 (``.vrs1``) are refused; their converter
(``tools/convert_vrs1_recording.py``) was removed together with the protocol 2
binding in vr_link 3.0.0 and exists only in the git history.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from ..link.messages.framing import UPLINK_MAX_PAYLOAD_BYTES, FramingError, RecordReader
from ..link.messages.uplink import UplinkKind, parse_uplink
from ..link.network.tcp_device import UplinkTcpServer, decode_operator_payload
from ..link.network.uplink_control import UplinkControl
from ..link.types import BODY_JOINT_NAMES, VRInputState
from .joint_convention import to_ik_convention

DEFAULT_POSE_PORT = 9102


def iter_operator_payloads(data: bytes) -> Iterator[bytes]:
    """Yield the packet payload of every complete OperatorState record in ``data``.

    Resynchronizes on the magic like the TCP receiver; other records (Hello)
    and a trailing partial record are skipped. Raises ValueError for a
    protocol 2 recording.
    """

    reader = RecordReader(max_payload_bytes=UPLINK_MAX_PAYLOAD_BYTES)
    payloads = reader.feed(data)
    if reader.legacy_magic is not None:
        raise ValueError(
            f"protocol 2 recording ({reader.legacy_magic} records) is not supported; "
            "its converter was removed with vr_link 3.0.0 (git history: tools/convert_vrs1_recording.py)"
        )
    for payload in payloads:
        try:
            kind = parse_uplink(payload).kind
        except FramingError:
            continue
        if kind is UplinkKind.OPERATOR_STATE:
            yield payload


class RecordingFileSource:
    """Replays an uplink recording with the ``UplinkTcpServer`` polling interface.

    Each ``advance`` call yields the next decodable record (looping at the
    end), so the replay runs at the caller's tick rate rather than the recorded
    timing. Body joints go through the same joint convention adapter as the
    live device.
    """

    def __init__(self, path: Path) -> None:
        try:
            self._payloads = list(iter_operator_payloads(Path(path).read_bytes()))
        except ValueError as error:
            raise ValueError(f"{path}: {error}") from error
        if not self._payloads:
            raise ValueError(f"No complete OperatorState records in {path}.")
        self._index = 0
        self._connected = False

    def start(self) -> None:
        self._connected = True

    def close(self) -> None:
        self._connected = False

    @property
    def receiving(self) -> bool:
        return self._connected

    def advance(self, dt: float) -> VRInputState:
        del dt
        now = time.monotonic()
        if not self._connected:
            return VRInputState(timestamp=now, connected=False)
        for _ in range(len(self._payloads)):
            payload = self._payloads[self._index]
            self._index = (self._index + 1) % len(self._payloads)
            state = decode_operator_payload(payload, timestamp=now, body_joint_adapter=to_ik_convention)
            if state is not None:
                return state
        return VRInputState(timestamp=now, connected=False)

    def __len__(self) -> int:
        return len(self._payloads)


def open_live_device(
    host: str, port: int, stale_timeout: float, control: UplinkControl | None = None
) -> UplinkTcpServer:
    """Uplink TCP server the headset connects to, with the IK joint convention applied; ``control`` carries the
    control plane of a 3.2 headset (None: the PC writes nothing on this connection)."""

    return UplinkTcpServer(
        host=host, port=port, stale_timeout=stale_timeout, body_joint_adapter=to_ik_convention, control=control
    )


def build_human_data(state: VRInputState) -> dict[str, list[np.ndarray]]:
    """Retargeting input (GMR human data): joint name -> [pos_xyz (m), quat_wxyz]."""

    return {
        name: [np.asarray(pose.position_m, dtype=np.float64), np.asarray(pose.quat_wxyz, dtype=np.float64)]
        for name, pose in zip(BODY_JOINT_NAMES, state.body_joints)
    }


def skeleton_complete(state: VRInputState) -> bool:
    """True when the record is connected and carries the full 24-joint skeleton."""

    return bool(state.connected) and len(state.body_joints) == len(BODY_JOINT_NAMES)


__all__ = [
    "DEFAULT_POSE_PORT",
    "RecordingFileSource",
    "build_human_data",
    "iter_operator_payloads",
    "open_live_device",
    "skeleton_complete",
]
