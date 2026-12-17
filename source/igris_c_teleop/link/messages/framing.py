"""VRL3 framing and the protocol version, shared by the uplink and the downlink.

Framing (same in both directions)::

    u32 magic   0x56524C33 ("VRL3"), big-endian
    u32 length  FlatBuffers payload size in bytes, big-endian
    payload     robros.vr.uplink.Packet (headset -> PC) or robros.vr.downlink.Packet (PC -> headset)

The first record each side sends on a connection is a ``Hello`` with its
protocol version; a receiver that sees another ``protocol_major`` reports it
and closes the connection (:meth:`HelloInfo.check`). The packet builders and
decoders live in :mod:`.uplink` and :mod:`.downlink`; senders frame a payload
with :func:`frame_payload` and receivers split the byte stream with
:class:`RecordReader`.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from importlib import metadata

import flatbuffers

PROTOCOL_MAJOR = 3
# 1 (vr_link 3.1.0): OperatorState.preview, StreamControl, RetargetPreview, CalibrationUnavailable, LinkStatus.dds_*,
# Beacon. 2 (vr_link 3.2.0): the control plane on 9102 (ControlRequest; ControlCatalog, ControlStatus,
# ControlResult), sent only to a peer whose Hello says 3.2. Additions only: an older peer skips what it does not know.
PROTOCOL_MINOR = 2

VRL3_MAGIC = 0x56524C33  # "VRL3"
VRL3_MAGIC_BYTES = VRL3_MAGIC.to_bytes(4, "big")
HEADER_FORMAT = ">II"
HEADER_SIZE = struct.calcsize(HEADER_FORMAT)  # 8
# Must equal the headset's MaxPacketBytes; a 1280x480 IDR is far below this.
DOWNLINK_MAX_PAYLOAD_BYTES = 8 * 1024 * 1024
# An OperatorState with both hand tables is under 4 KiB; a larger length field
# is a corrupt one.
UPLINK_MAX_PAYLOAD_BYTES = 64 * 1024

# Framing tags of protocol 2, recognized only to name the mismatch in the log.
LEGACY_MAGICS = {b"VRS1": "VRS1", b"VRL2": "VRL2"}

U32_MASK = 0xFFFFFFFF
U64_MASK = 0xFFFFFFFFFFFFFFFF


class FramingError(ValueError):
    """Bytes are not a valid VRL3 record or packet."""


class ProtocolMismatch(FramingError):
    """The peer speaks another protocol version."""


@dataclass(frozen=True)
class HelloInfo:
    protocol_major: int
    protocol_minor: int
    sender: str = ""

    def check(self) -> HelloInfo:
        """Raise :class:`ProtocolMismatch` unless the peer's major version is this build's."""

        if self.protocol_major != PROTOCOL_MAJOR:
            raise ProtocolMismatch(
                f"peer {self.sender or 'unknown'!r} speaks protocol "
                f"{self.protocol_major}.{self.protocol_minor}, this side {PROTOCOL_MAJOR}.{PROTOCOL_MINOR}"
            )
        return self


def sender_label() -> str:
    """``Hello.sender`` of this side: package name and version (log text, never parsed)."""

    try:
        return f"igris_c_teleop {metadata.version('igris_c_teleop')}"
    except metadata.PackageNotFoundError:
        return "igris_c_teleop"


def append_hello(builder: flatbuffers.Builder, fb, sender: str | None = None) -> int:
    """Append a Hello table with this build's version; ``fb`` is the generated uplink or downlink module."""

    sender_offset = builder.CreateString(sender_label() if sender is None else sender)
    fb.HelloStart(builder)
    fb.HelloAddProtocolMajor(builder, PROTOCOL_MAJOR)
    fb.HelloAddProtocolMinor(builder, PROTOCOL_MINOR)
    fb.HelloAddSender(builder, sender_offset)
    return fb.HelloEnd(builder)


def read_hello(hello) -> HelloInfo:
    """HelloInfo from a generated Hello object."""

    sender = hello.Sender()
    return HelloInfo(
        int(hello.ProtocolMajor()),
        int(hello.ProtocolMinor()),
        sender.decode("utf-8", "replace") if sender else "",
    )


def read_table(table, cls):
    """Instantiate generated table ``cls`` on a union body ``table``."""

    obj = cls()
    obj.Init(table.Bytes, table.Pos)
    return obj


def frame_payload(payload: bytes, max_payload_bytes: int = DOWNLINK_MAX_PAYLOAD_BYTES) -> bytes:
    """Prefix ``payload`` with the 8-byte VRL3 header."""

    size = len(payload)
    if size == 0 or size > max_payload_bytes:
        raise FramingError(f"payload size {size} outside 1..{max_payload_bytes}")
    return struct.pack(HEADER_FORMAT, VRL3_MAGIC, size) + payload


class RecordReader:
    """Incremental splitter of a VRL3 byte stream into payloads.

    Resynchronises on the magic after garbage or an oversize length and
    counts those events in :attr:`framing_errors`. :attr:`legacy_magic` names
    a protocol 2 framing tag seen where a record should start (None otherwise).
    """

    def __init__(self, max_payload_bytes: int = DOWNLINK_MAX_PAYLOAD_BYTES) -> None:
        self._buffer = bytearray()
        self._max_payload = int(max_payload_bytes)
        self.framing_errors = 0
        self.legacy_magic: str | None = None

    def reset(self) -> None:
        self._buffer.clear()

    @property
    def pending_bytes(self) -> int:
        return len(self._buffer)

    def feed(self, chunk: bytes) -> list[bytes]:
        self._buffer.extend(chunk)
        records: list[bytes] = []
        while len(self._buffer) >= HEADER_SIZE:
            magic, length = struct.unpack_from(HEADER_FORMAT, self._buffer, 0)
            if magic != VRL3_MAGIC or length == 0 or length > self._max_payload:
                self.framing_errors += 1
                if self.legacy_magic is None:
                    self.legacy_magic = LEGACY_MAGICS.get(bytes(self._buffer[:4]))
                self._resync()
                continue
            end = HEADER_SIZE + length
            if len(self._buffer) < end:
                break
            records.append(bytes(self._buffer[HEADER_SIZE:end]))
            del self._buffer[:end]
        return records

    def _resync(self) -> None:
        # Drop bytes up to the next magic candidate; keep a partial tail that
        # might be the start of one.
        index = self._buffer.find(VRL3_MAGIC_BYTES, 1)
        if index < 0:
            keep = 0
            for tail in (3, 2, 1):
                if self._buffer.endswith(VRL3_MAGIC_BYTES[:tail]):
                    keep = tail
                    break
            del self._buffer[: len(self._buffer) - keep]
        else:
            del self._buffer[:index]
