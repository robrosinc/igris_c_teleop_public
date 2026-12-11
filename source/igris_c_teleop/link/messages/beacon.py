"""``Beacon`` (3.1): announces this PC side on the LAN so the headset can list it.

One framed downlink ``Packet`` with a ``Beacon`` body per UDP datagram, broadcast
to port 9103 (:mod:`..network.beacon`). There is no ``Hello``: a datagram is not
a connection. The receiver takes the PC's address from the datagram and the TCP
ports from the body.
"""

from __future__ import annotations

from dataclasses import dataclass

import flatbuffers
import vr_link_downlink_generated as _fb

from .downlink import DownlinkKind, DownlinkPacket, finish_downlink
from .signals import SourceKind

DEFAULT_BEACON_PORT = 9103


@dataclass(frozen=True)
class BeaconInfo:
    name: str  # host name of the PC (list label)
    source: SourceKind = SourceKind.UNKNOWN
    downlink_port: int = 9100
    calibration_port: int = 9101
    uplink_port: int = 9102


def _port(name: str, value: int) -> int:
    port = int(value)
    if not 0 <= port <= 0xFFFF:
        raise ValueError(f"{name} {port} is not a port number")
    return port


def build_beacon_payload(info: BeaconInfo, *, seq: int = 0, wall_ns: int = 0) -> bytes:
    builder = flatbuffers.Builder(128)
    name = builder.CreateString(info.name)
    _fb.BeaconStart(builder)
    _fb.BeaconAddName(builder, name)
    _fb.BeaconAddSource(builder, int(info.source))
    _fb.BeaconAddDownlinkPort(builder, _port("downlink_port", info.downlink_port))
    _fb.BeaconAddCalibrationPort(builder, _port("calibration_port", info.calibration_port))
    _fb.BeaconAddUplinkPort(builder, _port("uplink_port", info.uplink_port))
    body = _fb.BeaconEnd(builder)
    return finish_downlink(builder, body, _fb.Message.Beacon, seq=seq, wall_ns=wall_ns)


def decode_beacon(packet: DownlinkPacket) -> BeaconInfo:
    beacon = packet.body(DownlinkKind.BEACON, _fb.Beacon)
    name = beacon.Name()
    try:
        source = SourceKind(beacon.Source())
    except ValueError:
        source = SourceKind.UNKNOWN
    return BeaconInfo(
        name=name.decode("utf-8", "replace") if name else "",
        source=source,
        downlink_port=int(beacon.DownlinkPort()),
        calibration_port=int(beacon.CalibrationPort()),
        uplink_port=int(beacon.UplinkPort()),
    )


__all__ = ["DEFAULT_BEACON_PORT", "BeaconInfo", "build_beacon_payload", "decode_beacon"]
