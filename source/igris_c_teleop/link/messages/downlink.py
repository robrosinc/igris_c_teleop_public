"""Downlink packet (PC -> headset): ``robros.vr.downlink.Packet { seq, wall_ns, sim_ns, body }``.

The per-message modules build a union body and wrap it with
:func:`finish_downlink`; receivers decode a payload with :func:`parse_downlink`
and hand the packet to the matching ``decode_*`` function.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass

import flatbuffers
import flatbuffers.table
import vr_link_downlink_generated as _fb

from .framing import U32_MASK, U64_MASK, FramingError, HelloInfo, append_hello, read_hello, read_table


class DownlinkKind(enum.IntEnum):
    """``Packet.body`` union discriminator (values are the generated ``Message`` enum)."""

    NONE = _fb.Message.NONE
    HELLO = _fb.Message.Hello
    STATE = _fb.Message.State
    VIDEO_FRAME = _fb.Message.VideoFrame
    CALIBRATION = _fb.Message.Calibration
    # 3.1
    RETARGET_PREVIEW = _fb.Message.RetargetPreview
    CALIBRATION_UNAVAILABLE = _fb.Message.CalibrationUnavailable
    BEACON = _fb.Message.Beacon
    # 3.2, sent on the uplink connection (9102)
    CONTROL_CATALOG = _fb.Message.ControlCatalog
    CONTROL_STATUS = _fb.Message.ControlStatus
    CONTROL_RESULT = _fb.Message.ControlResult


@dataclass(frozen=True)
class DownlinkPacket:
    seq: int
    wall_ns: int
    sim_ns: int
    # NONE also stands for a union member this build does not know (a newer minor version).
    kind: DownlinkKind
    # Union body as a raw table; decode with the matching messages.<kind> module.
    table: flatbuffers.table.Table | None

    def body(self, kind: DownlinkKind, cls):
        """The union body as generated table ``cls``; FramingError when the packet carries another kind."""

        if self.kind is not kind or self.table is None:
            raise FramingError(f"expected {kind.name}, got {self.kind.name}")
        return read_table(self.table, cls)


def finish_downlink(
    builder: flatbuffers.Builder, body_offset: int, body_type: int, *, seq: int, wall_ns: int, sim_ns: int = 0
) -> bytes:
    """Wrap an already-built union body in a Packet and return the payload bytes."""

    _fb.PacketStart(builder)
    _fb.PacketAddSeq(builder, int(seq) & U32_MASK)
    _fb.PacketAddWallNs(builder, int(wall_ns) & U64_MASK)
    _fb.PacketAddSimNs(builder, int(sim_ns) & U64_MASK)
    _fb.PacketAddBodyType(builder, int(body_type))
    _fb.PacketAddBody(builder, body_offset)
    builder.Finish(_fb.PacketEnd(builder))
    return bytes(builder.Output())


def parse_downlink(payload: bytes) -> DownlinkPacket:
    """Decode one Packet payload (without the 8-byte prefix)."""

    if len(payload) < 8:
        raise FramingError(f"payload too short for a Packet ({len(payload)} bytes)")
    try:
        packet = _fb.Packet.GetRootAs(payload, 0)
        body_type = packet.BodyType()
        table = packet.Body()
        try:
            kind = DownlinkKind(body_type)
        except ValueError:
            kind, table = DownlinkKind.NONE, None
        return DownlinkPacket(packet.Seq(), packet.WallNs(), packet.SimNs(), kind, table)
    except Exception as error:  # struct/index errors from a corrupt buffer
        raise FramingError(f"malformed Packet: {error}") from error


def build_hello_payload(*, seq: int = 0, wall_ns: int = 0, sender: str | None = None) -> bytes:
    builder = flatbuffers.Builder(96)
    body = append_hello(builder, _fb, sender)
    return finish_downlink(builder, body, _fb.Message.Hello, seq=seq, wall_ns=wall_ns)


def decode_hello(packet: DownlinkPacket) -> HelloInfo:
    return read_hello(packet.body(DownlinkKind.HELLO, _fb.Hello))
