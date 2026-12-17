"""Uplink (protocol 3, FlatBuffers) wire-protocol regression for igris_c_teleop.link.network.tcp_device.

Runs with only ``flatbuffers`` and ``pytest`` installed. Several tests slice
framed records at fixed byte offsets ([500:], [:100], [:200]); they rely on
``build_operator_record`` producing a record longer than that, which
``test_record_layout_is_stable`` guards.
"""

from __future__ import annotations

import inspect
import socket
import struct
import time

import pytest

import igris_c_teleop.link.network.tcp_device as tcp
from igris_c_teleop.link import types
from igris_c_teleop.link.messages import (
    PROTOCOL_MAJOR,
    UPLINK_MAX_PAYLOAD_BYTES,
    VRL3_MAGIC,
    RecordReader,
    UplinkKind,
    build_calibration_request_payload,
    build_uplink_hello_payload,
    frame_payload,
    framing,
    parse_uplink,
)

JOINT_COUNT = len(types.BODY_JOINT_NAMES)
ALL_VALID_MASK = (1 << (JOINT_COUNT + 1)) - 1  # 24 body joints + head bit
HELLO = frame_payload(build_uplink_hello_payload(seq=0))


def _joints(offset: float = 0.0):
    return [((offset + 0.01 * index, 0.2, 0.3), (1.0, 0.0, 0.0, 0.0)) for index in range(JOINT_COUNT)]


def _record(offset: float = 0.0, grip: float = 0.0) -> bytes:
    return tcp.build_operator_record(
        _joints(offset),
        valid_mask=ALL_VALID_MASK,
        timestamp_ns=42,
        head=((0.0, 0.0, 1.7), (1.0, 0.0, 0.0, 0.0)),
        left_input=types.ControllerInput(trigger=0.25, thumbstick=(0.1, -0.2)),
        right_input=types.ControllerInput(grip=grip, button_first=1.0),
    )


def _extract(data: bytes, reader: RecordReader | None = None):
    """Newest payload of ``data`` (None when no record completed) and the reader holding the rest."""

    reader = RecordReader(max_payload_bytes=UPLINK_MAX_PAYLOAD_BYTES) if reader is None else reader
    payloads = reader.feed(data)
    return (payloads[-1] if payloads else None), reader


def _swap_wx(joint_name: str, quat):
    """Trivial adapter for tests: swaps w and x so the effect is visible."""

    w, x, y, z = quat
    return (x, w, y, z)


def test_round_trip_fills_poses_and_controller_inputs():
    payload, _ = _extract(_record(grip=0.87))
    assert payload is not None

    state = tcp.decode_operator_payload(payload, timestamp=1.0)
    assert state is not None and state.connected
    assert len(state.body_joints) == JOINT_COUNT
    assert all(pose.valid for pose in state.body_joints)
    assert state.body_joints[3].position_m[0] == pytest.approx(0.03, abs=1e-6)
    assert state.right_input.grip == pytest.approx(0.87, abs=1e-6)
    assert state.right_input.button_first == pytest.approx(1.0)
    assert state.left_input.trigger == pytest.approx(0.25, abs=1e-6)
    assert state.left_input.thumbstick == pytest.approx((0.1, -0.2), abs=1e-6)
    assert state.left_input.tracked is False and state.right_input.tracked is False
    assert state.head.valid and state.head.position_m[2] == pytest.approx(1.7, abs=1e-6)


def test_record_is_a_framed_uplink_packet_with_seq_and_time():
    record = tcp.build_operator_record(_joints(), valid_mask=ALL_VALID_MASK, timestamp_ns=42, seq=17)
    assert record[:4] == b"VRL3" and struct.unpack(">I", record[4:8]) == (len(record) - 8,)
    packet = parse_uplink(record[8:])
    assert (packet.kind, packet.seq, packet.time_ns) == (UplinkKind.OPERATOR_STATE, 17, 42)


def test_valid_mask_marks_joints_and_head():
    record = tcp.build_operator_record(_joints(), valid_mask=0b101, timestamp_ns=1)
    state = tcp.decode_operator_payload(record[8:], timestamp=1.0)
    assert [pose.valid for pose in state.body_joints[:4]] == [True, False, True, False]
    assert not state.head.valid


def test_controller_tracked_round_trips():
    untracked = tcp.build_operator_record(_joints(), valid_mask=ALL_VALID_MASK, timestamp_ns=1)
    held = tcp.build_operator_record(
        _joints(), valid_mask=ALL_VALID_MASK, timestamp_ns=1, left_input=types.ControllerInput(tracked=True)
    )
    state = tcp.decode_operator_payload(_extract(untracked)[0], timestamp=1.0)
    assert state.left_input.tracked is False and state.right_input.tracked is False
    state = tcp.decode_operator_payload(_extract(held)[0], timestamp=1.0)
    assert state.left_input.tracked is True and state.right_input.tracked is False


def test_record_toggle_count_round_trips_and_defaults_to_zero():
    record = tcp.build_operator_record(
        _joints(),
        valid_mask=ALL_VALID_MASK,
        timestamp_ns=42,
        record_toggle_count=7,
    )
    payload, _ = _extract(record)
    state = tcp.decode_operator_payload(payload, timestamp=1.0)
    assert state is not None and state.record_toggle_count == 7

    payload, _ = _extract(_record())
    state = tcp.decode_operator_payload(payload, timestamp=1.0)
    assert state is not None and state.record_toggle_count == 0


def test_default_decode_keeps_wire_quaternions_raw():
    """Without an adapter the receiver returns exactly what the sender put on the wire."""

    joints = _joints()
    joints[0] = (joints[0][0], (0.0, 0.0, 1.0, 0.0))
    record = tcp.build_operator_record(joints, valid_mask=ALL_VALID_MASK, timestamp_ns=42)
    payload, _ = _extract(record)
    state = tcp.decode_operator_payload(payload, timestamp=1.0)
    assert state.body_joints[0].quat_wxyz == pytest.approx((0.0, 0.0, 1.0, 0.0), abs=1e-6)
    assert state.body_joints[1].quat_wxyz == pytest.approx((1.0, 0.0, 0.0, 0.0), abs=1e-6)
    assert state.head.quat_wxyz == pytest.approx((1.0, 0.0, 0.0, 0.0), abs=1e-6)


def test_body_joint_adapter_receives_joint_names_and_maps_body_only():
    calls = []

    def adapter(joint_name, quat):
        calls.append((joint_name, quat))
        return _swap_wx(joint_name, quat)

    payload, _ = _extract(_record())
    state = tcp.decode_operator_payload(payload, timestamp=1.0, body_joint_adapter=adapter)
    assert [name for name, _ in calls] == list(types.BODY_JOINT_NAMES)
    assert all(quat == pytest.approx((1.0, 0.0, 0.0, 0.0), abs=1e-6) for _, quat in calls)
    assert all(pose.quat_wxyz == pytest.approx((0.0, 1.0, 0.0, 0.0), abs=1e-6) for pose in state.body_joints)
    # Head is never adapted.
    assert state.head.quat_wxyz == pytest.approx((1.0, 0.0, 0.0, 0.0), abs=1e-6)


def test_newest_record_wins():
    payload, reader = _extract(_record(offset=0.1) + _record(offset=0.2))
    assert reader.pending_bytes == 0
    state = tcp.decode_operator_payload(payload, timestamp=1.0)
    assert state.body_joints[0].position_m[0] == pytest.approx(0.2, abs=1e-6)


def test_resynchronizes_after_mid_stream_join():
    """A receiver attaching mid-record sees a record tail before the first magic."""

    tail = _record(offset=0.9)[500:]
    payload, _ = _extract(tail + _record(offset=0.3))
    assert payload is not None
    state = tcp.decode_operator_payload(payload, timestamp=1.0)
    assert state.body_joints[0].position_m[0] == pytest.approx(0.3, abs=1e-6)


def test_stream_recovers_after_boundary_spanning_corruption():
    """A stale magic makes one boundary-spanning corrupt payload, then recovery.

    Length-prefixed framing cannot detect a truncated record whose header
    survived: the reader consumes bytes spanning into the next record. That
    payload is not the record that was sent (it may fail to decode or decode
    to stale poses); the records that follow must decode normally again.
    """

    truncated, following = _record(offset=0.9)[:100], _record(offset=0.3)
    corrupt, reader = _extract(truncated + following)
    assert corrupt is not None and corrupt != following[8:]

    recovered, _ = _extract(_record(offset=0.4), reader)
    assert recovered is not None
    state = tcp.decode_operator_payload(recovered, timestamp=1.0)
    assert state is not None
    assert state.body_joints[0].position_m[0] == pytest.approx(0.4, abs=1e-6)


def test_partial_record_completes_across_chunks():
    record = _record(offset=0.6)
    payload, reader = _extract(record[:200])
    assert payload is None
    payload, _ = _extract(record[200:], reader)
    assert payload is not None
    state = tcp.decode_operator_payload(payload, timestamp=1.0)
    assert state.body_joints[0].position_m[0] == pytest.approx(0.6, abs=1e-6)


def test_oversized_length_field_is_skipped():
    bogus = struct.pack(">II", VRL3_MAGIC, 2**24) + b"x" * 64
    payload, _ = _extract(bogus + _record(offset=0.7))
    assert payload is not None
    state = tcp.decode_operator_payload(payload, timestamp=1.0)
    assert state.body_joints[0].position_m[0] == pytest.approx(0.7, abs=1e-6)


def test_undecodable_and_non_operator_payloads_return_none():
    assert tcp.decode_operator_payload(b"\x01\x02\x03", timestamp=1.0) is None
    assert tcp.decode_operator_payload(build_uplink_hello_payload(), timestamp=1.0) is None
    assert tcp.decode_operator_payload(build_calibration_request_payload(), timestamp=1.0) is None


def _hand(tracked: bool = True, keypoint_count: int | None = None, x_step: float = 0.01):
    count = types.HAND_KEYPOINT_COUNT if keypoint_count is None else keypoint_count
    keypoints = tuple(
        types.TrackedPose(
            position_m=(x_step * index, 0.0, 0.0),
            # Wrist-relative: entry 1 (the wrist itself) is identity.
            quat_wxyz=(1.0, 0.0, 0.0, 0.0),
            valid=True,
        )
        for index in range(count)
    )
    return types.HandTrackingState(
        tracked=tracked,
        wrist=types.TrackedPose(position_m=(0.1, 0.2, 1.0), quat_wxyz=(0.0, 0.0, 1.0, 0.0), valid=True),
        keypoints=keypoints,
    )


def test_hands_absent_decode_to_none():
    payload, _ = _extract(_record())
    state = tcp.decode_operator_payload(payload, timestamp=1.0)
    assert state.left_hand is None
    assert state.right_hand is None


def test_record_layout_is_stable():
    """Guards the byte-offset-sensitive resync/corruption tests above."""

    with_none = tcp.build_operator_record(
        _joints(), valid_mask=ALL_VALID_MASK, timestamp_ns=42, left_hand=None, right_hand=None
    )
    without = tcp.build_operator_record(_joints(), valid_mask=ALL_VALID_MASK, timestamp_ns=42)
    assert with_none == without and len(without) > 600


def test_hand_round_trip():
    record = tcp.build_operator_record(
        _joints(),
        valid_mask=ALL_VALID_MASK,
        timestamp_ns=42,
        left_hand=_hand(x_step=0.01),
        right_hand=_hand(x_step=0.02),
    )
    payload, _ = _extract(record)
    # Even with an adapter, hand poses stay raw.
    state = tcp.decode_operator_payload(payload, timestamp=1.0, body_joint_adapter=_swap_wx)

    for hand, x_step in ((state.left_hand, 0.01), (state.right_hand, 0.02)):
        assert hand is not None and hand.tracked
        assert hand.wrist.valid
        assert hand.wrist.position_m == pytest.approx((0.1, 0.2, 1.0), abs=1e-6)
        assert hand.wrist.quat_wxyz == pytest.approx((0.0, 0.0, 1.0, 0.0), abs=1e-6)
        assert len(hand.keypoints) == types.HAND_KEYPOINT_COUNT
        assert hand.keypoints[1].position_m == pytest.approx((x_step, 0.0, 0.0), abs=1e-6)
        assert hand.keypoints[1].quat_wxyz == pytest.approx((1.0, 0.0, 0.0, 0.0), abs=1e-6)
        assert hand.keypoints[25].position_m[0] == pytest.approx(25 * x_step, abs=1e-6)
        assert all(keypoint.valid for keypoint in hand.keypoints)


def test_untracked_hand_round_trip():
    record = tcp.build_operator_record(
        _joints(), valid_mask=ALL_VALID_MASK, timestamp_ns=42, left_hand=_hand(tracked=False)
    )
    payload, _ = _extract(record)
    state = tcp.decode_operator_payload(payload, timestamp=1.0)
    assert state.left_hand is not None and not state.left_hand.tracked
    assert state.right_hand is None


def test_malformed_keypoint_count_degrades_to_untracked():
    """A bad hand table must not drop the record: body/head stay usable."""

    record = tcp.build_operator_record(
        _joints(offset=0.5), valid_mask=ALL_VALID_MASK, timestamp_ns=42, left_hand=_hand(keypoint_count=5)
    )
    payload, _ = _extract(record)
    state = tcp.decode_operator_payload(payload, timestamp=1.0)
    assert state is not None and state.connected
    assert state.body_joints[0].position_m[0] == pytest.approx(0.5, abs=1e-6)
    assert state.left_hand is not None and not state.left_hand.tracked
    assert state.left_hand.keypoints == ()


def test_default_port_is_9102():
    assert inspect.signature(tcp.UplinkTcpServer).parameters["port"].default == 9102


def _receive_one(vr_device: tcp.UplinkTcpServer, stream: bytes, wait_s: float = 5.0):
    """Send ``stream`` on one connection and poll until a connected state arrives (or ``wait_s`` passes)."""

    vr_device.start()
    try:
        port = vr_device._server_socket.getsockname()[1]
        with socket.create_connection(("127.0.0.1", port), timeout=5.0) as conn:
            conn.sendall(stream)
            deadline = time.monotonic() + wait_s
            state = None
            while time.monotonic() < deadline:
                state = vr_device.advance(0.0)
                if state.connected:
                    break
                time.sleep(0.01)
            return state
    finally:
        vr_device.close()


def test_device_receives_operator_state_over_socket():
    """End-to-end: real socket, receive thread, advance() sees the input."""

    device = tcp.UplinkTcpServer(host="127.0.0.1", port=0)
    state = _receive_one(device, HELLO + _record(grip=0.6))
    assert state is not None and state.connected
    assert state.right_input.grip == pytest.approx(0.6, abs=1e-6)
    assert state.body_joints[0].quat_wxyz == pytest.approx((1.0, 0.0, 0.0, 0.0), abs=1e-6)
    assert device.rejected_connections == 0


def test_device_passes_adapter_through_advance():
    state = _receive_one(tcp.UplinkTcpServer(host="127.0.0.1", port=0, body_joint_adapter=_swap_wx), HELLO + _record())
    assert state is not None and state.connected
    assert state.body_joints[0].quat_wxyz == pytest.approx((0.0, 1.0, 0.0, 0.0), abs=1e-6)
    assert state.head.quat_wxyz == pytest.approx((1.0, 0.0, 0.0, 0.0), abs=1e-6)


def test_device_rejects_a_connection_without_hello():
    device = tcp.UplinkTcpServer(host="127.0.0.1", port=0)
    state = _receive_one(device, _record(), wait_s=0.5)
    assert state is not None and not state.connected
    assert device.rejected_connections == 1


def test_device_rejects_a_protocol_2_headset():
    device = tcp.UplinkTcpServer(host="127.0.0.1", port=0)
    vrs1 = struct.pack(">II", 0x56525331, 64) + b"x" * 64
    state = _receive_one(device, vrs1 + vrs1, wait_s=0.5)
    assert state is not None and not state.connected
    assert device.rejected_connections == 1


def test_device_rejects_another_major_version(monkeypatch):
    monkeypatch.setattr(framing, "PROTOCOL_MAJOR", PROTOCOL_MAJOR + 1)
    newer_hello = frame_payload(build_uplink_hello_payload(seq=0))
    monkeypatch.setattr(framing, "PROTOCOL_MAJOR", PROTOCOL_MAJOR)
    device = tcp.UplinkTcpServer(host="127.0.0.1", port=0)
    state = _receive_one(device, newer_hello + _record(), wait_s=0.5)
    assert state is not None and not state.connected
    assert device.rejected_connections == 1


def test_teleop_state_round_trips_and_defaults_to_unknown():
    assert tcp.decode_operator_payload(_record()[8:], timestamp=0.0).teleop_state is types.TeleopState.UNKNOWN
    record = tcp.build_operator_record(
        _joints(), valid_mask=ALL_VALID_MASK, timestamp_ns=1, teleop_state=types.TeleopState.RESUMING
    )
    assert tcp.decode_operator_payload(record[8:], timestamp=0.0).teleop_state is types.TeleopState.RESUMING
    assert types.TeleopState.from_wire(99) is types.TeleopState.UNKNOWN
    assert [s.value for s in types.TeleopState] == [0, 1, 2, 3, 4, 5]


def test_resume_count_round_trips_and_defaults_to_none():
    assert tcp.decode_operator_payload(_record()[8:], timestamp=0.0).resume_count == 0
    record = tcp.build_operator_record(
        _joints(),
        valid_mask=ALL_VALID_MASK,
        timestamp_ns=1,
        teleop_state=types.TeleopState.RESUMING,
        resume_count=2**31 - 1,
    )
    decoded = tcp.decode_operator_payload(record[8:], timestamp=0.0)
    assert decoded.resume_count == 2**31 - 1 and decoded.teleop_state is types.TeleopState.RESUMING


def test_source_timestamp_is_the_wire_value_not_the_receive_time():
    # The receive time goes into `timestamp`; the sender clock stays available for consumers
    # that need the spacing between records (it is unrelated to the host clock).
    decoded = tcp.decode_operator_payload(_record()[8:], timestamp=123.5)
    assert decoded.source_timestamp_ns == 42 and decoded.timestamp == 123.5
    record = tcp.build_operator_record(_joints(), valid_mask=ALL_VALID_MASK, timestamp_ns=2**63 + 5)
    assert tcp.decode_operator_payload(record[8:], timestamp=0.0).source_timestamp_ns == 2**63 + 5
    # States built without a wire record (disconnected, synthetic sources) report none.
    assert types.VRInputState().source_timestamp_ns == 0
