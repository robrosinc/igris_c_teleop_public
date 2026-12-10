"""VRL3 framing: golden prefix, stream splitting/resync, packet and Hello round-trips."""

import struct

import pytest

from igris_c_teleop.link.messages import (
    HEADER_SIZE,
    PROTOCOL_MAJOR,
    PROTOCOL_MINOR,
    UPLINK_MAX_PAYLOAD_BYTES,
    VRL3_MAGIC,
    DownlinkKind,
    FramingError,
    HelloInfo,
    ProtocolMismatch,
    RecordReader,
    SignalsSample,
    SourceKind,
    UplinkKind,
    build_calibration_request_payload,
    build_hello_payload,
    build_state_payload,
    build_uplink_hello_payload,
    decode_hello,
    decode_state,
    decode_uplink_hello,
    frame_payload,
    parse_downlink,
    parse_uplink,
)


def _state(sample: SignalsSample, *, seq: int = 1, wall_ns: int = 2, sim_ns: int = 0) -> bytes:
    return build_state_payload(None, sample, seq=seq, wall_ns=wall_ns, sim_ns=sim_ns)


def test_frame_prefix_is_magic_then_length_big_endian():
    framed = frame_payload(b"abc")
    assert framed[:4] == b"VRL3"
    assert struct.unpack(">I", framed[4:8]) == (3,)
    assert framed[8:] == b"abc"
    assert VRL3_MAGIC == 0x56524C33 and HEADER_SIZE == 8


def test_frame_rejects_empty_and_oversize_payloads():
    with pytest.raises(FramingError):
        frame_payload(b"")
    with pytest.raises(FramingError):
        frame_payload(b"x" * (8 * 1024 * 1024 + 1))
    with pytest.raises(FramingError):
        frame_payload(b"x" * (UPLINK_MAX_PAYLOAD_BYTES + 1), UPLINK_MAX_PAYLOAD_BYTES)


def test_downlink_packet_round_trip_carries_timestamps_and_kind():
    packet = parse_downlink(_state(SignalsSample(True, SourceKind.MUJOCO), seq=7, wall_ns=123, sim_ns=456))
    assert (packet.seq, packet.wall_ns, packet.sim_ns, packet.kind) == (7, 123, 456, DownlinkKind.STATE)
    assert decode_state(packet) == (None, SignalsSample(True, SourceKind.MUJOCO))


def test_hello_carries_this_builds_protocol_version_in_both_directions():
    assert (PROTOCOL_MAJOR, PROTOCOL_MINOR) == (3, 0)
    down = parse_downlink(build_hello_payload(seq=0, wall_ns=5, sender="pc"))
    assert down.kind is DownlinkKind.HELLO and (down.seq, down.wall_ns) == (0, 5)
    assert decode_hello(down) == HelloInfo(PROTOCOL_MAJOR, PROTOCOL_MINOR, "pc")
    up = parse_uplink(build_uplink_hello_payload(seq=0, sender="headset"))
    assert up.kind is UplinkKind.HELLO and up.time_ns == 0
    assert decode_uplink_hello(up).check() == HelloInfo(PROTOCOL_MAJOR, PROTOCOL_MINOR, "headset")
    assert decode_hello(parse_downlink(build_hello_payload())).sender.startswith("igris_c_teleop")


def test_hello_check_rejects_another_major_and_accepts_another_minor():
    assert HelloInfo(PROTOCOL_MAJOR, PROTOCOL_MINOR + 4).check().protocol_minor == PROTOCOL_MINOR + 4
    with pytest.raises(ProtocolMismatch):
        HelloInfo(PROTOCOL_MAJOR + 1, 0, "newer").check()
    with pytest.raises(ProtocolMismatch):
        HelloInfo(2, 1).check()


def test_calibration_request_is_an_empty_uplink_body():
    packet = parse_uplink(build_calibration_request_payload(seq=1))
    assert packet.kind is UplinkKind.CALIBRATION_REQUEST and (packet.seq, packet.time_ns) == (1, 0)
    with pytest.raises(FramingError):
        decode_uplink_hello(packet)


def test_decoders_reject_a_packet_of_another_kind():
    with pytest.raises(FramingError):
        decode_state(parse_downlink(build_hello_payload()))
    with pytest.raises(FramingError):
        decode_hello(parse_downlink(_state(SignalsSample())))


def test_parse_rejects_garbage():
    for parse in (parse_downlink, parse_uplink):
        with pytest.raises(FramingError):
            parse(b"\x00" * 4)
        with pytest.raises(FramingError):
            parse(b"not a packet at all, definitely")


def test_record_reader_splits_and_reassembles_partial_chunks():
    payloads = [_state(SignalsSample(i % 2 == 0), seq=i, wall_ns=i) for i in range(3)]
    stream = b"".join(frame_payload(p) for p in payloads)
    reader = RecordReader()
    out = []
    for i in range(0, len(stream), 5):
        out.extend(reader.feed(stream[i : i + 5]))
    assert out == payloads and reader.pending_bytes == 0 and reader.framing_errors == 0
    assert reader.legacy_magic is None


def test_record_reader_resyncs_after_garbage_and_bad_length():
    good = frame_payload(_state(SignalsSample(), seq=9, wall_ns=9))
    bad_length = struct.pack(">II", VRL3_MAGIC, 0) + b"zz"
    reader = RecordReader()
    out = reader.feed(b"junkVR" + bad_length + b"L3broken" + good + b"VR")
    assert out == [good[8:]]
    assert reader.framing_errors >= 2
    assert reader.pending_bytes == 2  # a possible magic prefix is kept
    out = reader.feed(good[2:])
    assert out == [good[8:]]
    assert reader.legacy_magic is None


def test_record_reader_names_a_protocol_2_stream():
    for tag in (b"VRS1", b"VRL2"):
        reader = RecordReader()
        assert reader.feed(tag + struct.pack(">I", 16) + b"x" * 16) == []
        assert reader.legacy_magic == tag.decode() and reader.framing_errors >= 1


def test_state_carries_the_producer_feedback_and_defaults_to_idle():
    full = SignalsSample(True, SourceKind.ROBOT, converging=True, arm_hold_left=True, arm_hold_right=False)
    _, decoded = decode_state(parse_downlink(_state(full)))
    assert decoded == full
    _, idle = decode_state(parse_downlink(_state(SignalsSample())))
    assert idle == SignalsSample()


def test_state_carries_the_converged_resume_id():
    _, echoed = decode_state(parse_downlink(_state(SignalsSample(converged_resume_count=2**31 - 1))))
    assert echoed.converged_resume_count == 2**31 - 1 and not echoed.converging
    assert decode_state(parse_downlink(_state(SignalsSample())))[1].converged_resume_count == 0
