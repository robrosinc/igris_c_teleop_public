"""Uplink packet (headset -> PC): ``robros.vr.uplink.Packet { seq, time_ns, body }``.

Packet level only: the ``OperatorState`` body is built and decoded in
:mod:`..network.tcp_device`. The builders here are what a Python client sends
(tests, diagnostics, the recording converter); the headset is the real sender.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass

import flatbuffers
import flatbuffers.table
import vr_link_uplink_generated as _fb

from .framing import U32_MASK, U64_MASK, FramingError, HelloInfo, append_hello, read_hello, read_table


class UplinkKind(enum.IntEnum):
    """``Packet.body`` union discriminator (values are the generated ``Message`` enum)."""

    NONE = _fb.Message.NONE
    HELLO = _fb.Message.Hello
    OPERATOR_STATE = _fb.Message.OperatorState
    CALIBRATION_REQUEST = _fb.Message.CalibrationRequest
    STREAM_CONTROL = _fb.Message.StreamControl  # 3.1, sent on the downlink connection (9100)
    CONTROL_REQUEST = _fb.Message.ControlRequest  # 3.2, sent on the uplink connection (9102)


@dataclass(frozen=True)
class StreamRequest:
    """Which video streams the headset wants (wire ``StreamControl``); the defaults are those of a new connection."""

    eyes: bool = True
    head_rgb: bool = False


@dataclass(frozen=True)
class UplinkPacket:
    seq: int
    time_ns: int
    # NONE also stands for a union member this build does not know (a newer minor version).
    kind: UplinkKind
    table: flatbuffers.table.Table | None

    def body(self, kind: UplinkKind, cls):
        """The union body as generated table ``cls``; FramingError when the packet carries another kind."""

        if self.kind is not kind or self.table is None:
            raise FramingError(f"expected {kind.name}, got {self.kind.name}")
        return read_table(self.table, cls)


def finish_uplink(
    builder: flatbuffers.Builder, body_offset: int, body_type: int, *, seq: int, time_ns: int = 0
) -> bytes:
    """Wrap an already-built union body in a Packet and return the payload bytes."""

    _fb.PacketStart(builder)
    _fb.PacketAddSeq(builder, int(seq) & U32_MASK)
    _fb.PacketAddTimeNs(builder, int(time_ns) & U64_MASK)
    _fb.PacketAddBodyType(builder, int(body_type))
    _fb.PacketAddBody(builder, body_offset)
    builder.Finish(_fb.PacketEnd(builder))
    return bytes(builder.Output())


def parse_uplink(payload: bytes) -> UplinkPacket:
    """Decode one Packet payload (without the 8-byte prefix)."""

    if len(payload) < 8:
        raise FramingError(f"payload too short for a Packet ({len(payload)} bytes)")
    try:
        packet = _fb.Packet.GetRootAs(payload, 0)
        body_type = packet.BodyType()
        table = packet.Body()
        try:
            kind = UplinkKind(body_type)
        except ValueError:
            kind, table = UplinkKind.NONE, None
        return UplinkPacket(packet.Seq(), packet.TimeNs(), kind, table)
    except Exception as error:  # struct/index errors from a corrupt buffer
        raise FramingError(f"malformed Packet: {error}") from error


def build_uplink_hello_payload(*, seq: int = 0, sender: str | None = None) -> bytes:
    builder = flatbuffers.Builder(96)
    body = append_hello(builder, _fb, sender)
    return finish_uplink(builder, body, _fb.Message.Hello, seq=seq)


def decode_uplink_hello(packet: UplinkPacket) -> HelloInfo:
    return read_hello(packet.body(UplinkKind.HELLO, _fb.Hello))


def build_calibration_request_payload(*, seq: int = 0) -> bytes:
    builder = flatbuffers.Builder(32)
    _fb.CalibrationRequestStart(builder)
    body = _fb.CalibrationRequestEnd(builder)
    return finish_uplink(builder, body, _fb.Message.CalibrationRequest, seq=seq)


def build_stream_control_payload(request: StreamRequest, *, seq: int = 0) -> bytes:
    """The headset's side of ``StreamControl`` (tests, diagnostics)."""

    builder = flatbuffers.Builder(32)
    _fb.StreamControlStart(builder)
    _fb.StreamControlAddEyes(builder, bool(request.eyes))
    _fb.StreamControlAddHeadRgb(builder, bool(request.head_rgb))
    body = _fb.StreamControlEnd(builder)
    return finish_uplink(builder, body, _fb.Message.StreamControl, seq=seq)


def decode_stream_control(packet: UplinkPacket) -> StreamRequest:
    control = packet.body(UplinkKind.STREAM_CONTROL, _fb.StreamControl)
    return StreamRequest(eyes=bool(control.Eyes()), head_rgb=bool(control.HeadRgb()))
