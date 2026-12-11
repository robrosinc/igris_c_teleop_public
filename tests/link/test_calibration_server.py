"""Calibration request/response (framed protocol 3 packets) over loopback."""

import socket
import struct

import pytest

from igris_c_teleop.link.calibration import ideal, schema
from igris_c_teleop.link.messages import (
    PROTOCOL_MAJOR,
    DownlinkKind,
    RecordReader,
    build_calibration_request_payload,
    build_uplink_hello_payload,
    decode_calibration,
    decode_hello,
    frame_payload,
    parse_downlink,
)
from igris_c_teleop.link.messages import framing
from igris_c_teleop.link.network.calibration_server import (
    CalibrationServer,
    LatestValueProvider,
    request_calibration,
    static_provider,
)

CAL = ideal.ideal_stereo_from_fovy(640, 480, 90.0, 14.0, 52.152)


def test_request_returns_a_decoded_calibration():
    with CalibrationServer(static_provider(CAL), host="127.0.0.1", port=0, request_timeout=1.0) as server:
        cal = request_calibration("127.0.0.1", server.port)
    assert cal["left"]["fx"] == pytest.approx(240.0)
    assert (cal["image_width"], cal["image_height"]) == (640, 480)
    assert "camera_model" not in cal
    assert server.served_count == 1


def test_not_ready_provider_is_answered_as_an_error():
    provider = LatestValueProvider()
    with CalibrationServer(provider, host="127.0.0.1", port=0, request_timeout=1.0) as server:
        with pytest.raises(schema.CalibrationError):
            request_calibration("127.0.0.1", server.port)
        provider.set(CAL)
        assert request_calibration("127.0.0.1", server.port)["image_width"] == 640
    assert server.failed_count == 1 and server.served_count == 1


def test_provider_is_called_per_request():
    calls = []

    def provider():
        calls.append(1)
        return CAL

    with CalibrationServer(provider, host="127.0.0.1", port=0, request_timeout=1.0) as server:
        request_calibration("127.0.0.1", server.port)
        request_calibration("127.0.0.1", server.port)
    assert len(calls) == 2


def _read_all(conn):
    chunks = []
    while True:
        chunk = conn.recv(65536)
        if not chunk:
            break
        chunks.append(chunk)
    return b"".join(chunks)


def _reply_packets(reply: bytes):
    return [parse_downlink(record) for record in RecordReader().feed(reply)]


def test_reply_is_hello_then_calibration():
    with CalibrationServer(static_provider(CAL), host="127.0.0.1", port=0, request_timeout=1.0) as server:
        with socket.create_connection(("127.0.0.1", server.port), timeout=5.0) as conn:
            conn.sendall(
                frame_payload(build_uplink_hello_payload(seq=0))
                + frame_payload(build_calibration_request_payload(seq=1))
            )
            packets = _reply_packets(_read_all(conn))
    assert [(p.kind, p.seq) for p in packets] == [(DownlinkKind.HELLO, 0), (DownlinkKind.CALIBRATION, 1)]
    assert decode_hello(packets[0]).protocol_major == PROTOCOL_MAJOR
    assert decode_calibration(packets[1])["image_height"] == 480


def test_text_request_is_answered_anyway():
    with CalibrationServer(static_provider(CAL), host="127.0.0.1", port=0, request_timeout=0.2) as server:
        with socket.create_connection(("127.0.0.1", server.port), timeout=5.0) as conn:
            conn.sendall(b"GET_CALIBRATION\n")  # not a frame: answered anyway (diagnostics)
            packets = _reply_packets(_read_all(conn))
    assert [p.kind for p in packets] == [DownlinkKind.HELLO, DownlinkKind.CALIBRATION]
    assert decode_calibration(packets[1])["image_height"] == 480


def test_bare_connect_and_hello_without_request_are_answered_after_timeout():
    with CalibrationServer(static_provider(CAL), host="127.0.0.1", port=0, request_timeout=0.2) as server:
        with socket.create_connection(("127.0.0.1", server.port), timeout=5.0) as conn:
            packets = _reply_packets(_read_all(conn))
        assert decode_calibration(packets[1])["left"]["fx"] == pytest.approx(240.0)
        with socket.create_connection(("127.0.0.1", server.port), timeout=5.0) as conn:
            conn.sendall(frame_payload(build_uplink_hello_payload(seq=0)))
            packets = _reply_packets(_read_all(conn))
        assert [p.kind for p in packets] == [DownlinkKind.HELLO, DownlinkKind.CALIBRATION]
    assert server.served_count == 2


def test_another_protocol_version_gets_no_reply(monkeypatch):
    with CalibrationServer(static_provider(CAL), host="127.0.0.1", port=0, request_timeout=1.0) as server:
        # A protocol 2 headset: VRL2 framing.
        with socket.create_connection(("127.0.0.1", server.port), timeout=5.0) as conn:
            conn.sendall(b"VRL2" + struct.pack(">I", 16) + b"x" * 16)
            assert _read_all(conn) == b""
        # A request without a Hello first.
        with socket.create_connection(("127.0.0.1", server.port), timeout=5.0) as conn:
            conn.sendall(frame_payload(build_calibration_request_payload(seq=0)))
            assert _read_all(conn) == b""
        # A Hello of another major version (built by a peer whose constant differs).
        monkeypatch.setattr(framing, "PROTOCOL_MAJOR", PROTOCOL_MAJOR + 1)
        newer_hello = frame_payload(build_uplink_hello_payload(seq=0))
        monkeypatch.setattr(framing, "PROTOCOL_MAJOR", PROTOCOL_MAJOR)
        with socket.create_connection(("127.0.0.1", server.port), timeout=5.0) as conn:
            conn.sendall(newer_hello + frame_payload(build_calibration_request_payload(seq=1)))
            assert _read_all(conn) == b""
    assert server.failed_count == 3 and server.served_count == 0
