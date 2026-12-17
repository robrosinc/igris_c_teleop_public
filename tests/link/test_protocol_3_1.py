"""vr_link 3.1 additions: StreamControl, RetargetPreview, CalibrationUnavailable, Beacon, LinkStatus DDS fields."""

from __future__ import annotations

import socket
import time

import igris_c_teleop.link.network.tcp_device as tcp
import pytest
from igris_c_teleop.link import types
from igris_c_teleop.link.calibration import ideal, schema
from igris_c_teleop.link.messages import (
    PROTOCOL_MAJOR,
    PROTOCOL_MINOR,
    UPLINK_MAX_PAYLOAD_BYTES,
    BeaconInfo,
    CalibrationUnavailableReason,
    DownlinkKind,
    RecordReader,
    RetargetPreviewSample,
    SignalsSample,
    SourceKind,
    StreamRequest,
    UplinkKind,
    VideoStream,
    build_beacon_payload,
    build_calibration_request_payload,
    build_calibration_unavailable_payload,
    build_retarget_preview_payload,
    build_state_payload,
    build_stream_control_payload,
    build_uplink_hello_payload,
    decode_beacon,
    decode_calibration_unavailable,
    decode_hello,
    decode_state,
    decode_stream_control,
    decode_video_frame,
    frame_payload,
    parse_downlink,
    parse_uplink,
)
from igris_c_teleop.link.messages.preview import decode_retarget_preview
from igris_c_teleop.link.messages.teleop_dds import (
    RETARGET_PREVIEW_FRAME_ID,
    RETARGET_PREVIEW_JOINT_COUNT,
    encode_retarget_preview,
)
from igris_c_teleop.link.messages.teleop_dds import decode_retarget_preview as decode_preview_joy
from igris_c_teleop.link.network.beacon import BeaconSender, broadcast_addresses
from igris_c_teleop.link.network.calibration_server import (
    CalibrationServer,
    CalibrationUnavailable,
    LatestValueProvider,
    not_configured_provider,
    request_calibration,
    static_provider,
    unavailable_reason,
)
from igris_c_teleop.robot.dds.channel import pinned_interfaces
from igris_c_teleop.link.network.tcp_server import DownlinkTcpServer
from igris_c_teleop.app import stream_config
from igris_c_teleop.downlink import config

JOINT_COUNT = len(types.BODY_JOINT_NAMES)
ALL_VALID_MASK = (1 << (JOINT_COUNT + 1)) - 1
CAL = ideal.ideal_stereo_from_fovy(320, 240, 90.0, 14.0, 52.152)
PREVIEW = RetargetPreviewSample(
    joints=tuple(0.01 * i for i in range(RETARGET_PREVIEW_JOINT_COUNT)),
    base_position_m=(0.1, -0.2, 0.9),
    base_quat_wxyz=(0.5, 0.5, -0.5, 0.5),
    seq=7,
    stamp_ns=1_700_000_000_000_000_123,
)


def _joints(offset: float = 0.0):
    return [((offset + 0.01 * index, 0.2, 0.3), (1.0, 0.0, 0.0, 0.0)) for index in range(JOINT_COUNT)]


def _payload(record: bytes) -> bytes:
    payloads = RecordReader(max_payload_bytes=UPLINK_MAX_PAYLOAD_BYTES).feed(record)
    assert len(payloads) == 1
    return payloads[0]


def _attached_server(**kwargs) -> DownlinkTcpServer:
    server = DownlinkTcpServer(**kwargs)
    server._attach_client()  # an attached client without sockets
    return server


def _drain(server):
    reader = RecordReader()
    out = []
    while not server._queue.empty():
        out.extend(parse_downlink(p) for p in reader.feed(server._queue.get_nowait()))
    assert out and out[0].kind is DownlinkKind.HELLO
    return out[1:]


def _wait(predicate, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


# --- version ------------------------------------------------------------------------------


def test_hello_announces_minor_1():
    assert (PROTOCOL_MAJOR, PROTOCOL_MINOR) == (3, 1)
    server = _attached_server(send_calibration=False)
    hello = decode_hello(parse_downlink(RecordReader().feed(server._queue.get_nowait())[0]))
    assert (hello.protocol_major, hello.protocol_minor) == (3, 1)


# --- message round trips ------------------------------------------------------------------


@pytest.mark.parametrize("request_", [StreamRequest(), StreamRequest(eyes=False, head_rgb=True)])
def test_stream_control_round_trip(request_):
    packet = parse_uplink(build_stream_control_payload(request_, seq=4))
    assert packet.kind is UplinkKind.STREAM_CONTROL and packet.seq == 4
    assert decode_stream_control(packet) == request_
    # The defaults are what a headset that never sends the record gets: stereo video, no head stream.
    assert StreamRequest() == StreamRequest(eyes=True, head_rgb=False)


def test_retarget_preview_record_round_trip():
    packet = parse_downlink(build_retarget_preview_payload(PREVIEW, seq=9, wall_ns=PREVIEW.stamp_ns))
    assert packet.kind is DownlinkKind.RETARGET_PREVIEW and (packet.seq, packet.wall_ns) == (9, PREVIEW.stamp_ns)
    decoded = decode_retarget_preview(packet)
    assert decoded.joints == pytest.approx(PREVIEW.joints) and len(decoded.joints) == RETARGET_PREVIEW_JOINT_COUNT
    assert decoded.base_position_m == pytest.approx(PREVIEW.base_position_m)
    assert decoded.base_quat_wxyz == pytest.approx(PREVIEW.base_quat_wxyz)


def test_retarget_preview_dds_layout():
    frame_id, axes, buttons = encode_retarget_preview(PREVIEW)
    assert frame_id == RETARGET_PREVIEW_FRAME_ID == "igris_c.retarget_preview.v1"
    assert len(axes) == 38 and buttons == [7]
    assert axes[:31] == pytest.approx(PREVIEW.joints) and axes[31:] == [0.1, -0.2, 0.9, 0.5, 0.5, -0.5, 0.5]
    decoded = decode_preview_joy(frame_id, axes, buttons, stamp_ns=5)
    assert decoded.base_quat_wxyz == PREVIEW.base_quat_wxyz and decoded.seq == 7 and decoded.stamp_ns == 5
    assert decode_preview_joy("igris_c.motion_feedback.v1", axes, buttons) is None
    with pytest.raises(ValueError):
        encode_retarget_preview(RetargetPreviewSample(joints=(0.0,) * 30))
    with pytest.raises(ValueError):
        encode_retarget_preview(RetargetPreviewSample(joints=(float("nan"),) * 31))


@pytest.mark.parametrize("reason", list(CalibrationUnavailableReason))
def test_calibration_unavailable_round_trip(reason):
    packet = parse_downlink(build_calibration_unavailable_payload(reason, "why", seq=1, wall_ns=3))
    assert packet.kind is DownlinkKind.CALIBRATION_UNAVAILABLE
    assert decode_calibration_unavailable(packet) == (reason, "why")


def test_beacon_round_trip():
    info = BeaconInfo(name="pc-1", source=SourceKind.MUJOCO, downlink_port=9200, calibration_port=9201, uplink_port=9)
    packet = parse_downlink(build_beacon_payload(info, seq=2, wall_ns=11))
    assert packet.kind is DownlinkKind.BEACON and (packet.seq, packet.wall_ns) == (2, 11)
    assert decode_beacon(packet) == info
    with pytest.raises(ValueError):
        build_beacon_payload(BeaconInfo(name="x", downlink_port=70000))


def test_link_status_carries_the_dds_settings():
    sample = SignalsSample(source=SourceKind.ROBOT, dds_domain_id=7, dds_namespace="igris_c_x", dds_interface="eth9")
    _, decoded = decode_state(parse_downlink(build_state_payload(None, sample, seq=1, wall_ns=1)))
    assert (decoded.dds_domain_id, decoded.dds_namespace, decoded.dds_interface) == (7, "igris_c_x", "eth9")
    _, plain = decode_state(parse_downlink(build_state_payload(None, SignalsSample(), seq=1, wall_ns=1)))
    assert (plain.dds_domain_id, plain.dds_namespace, plain.dds_interface) == (-1, "", "")


def test_pinned_interfaces_reads_the_cyclonedds_setting(tmp_path, monkeypatch):
    xml = '<CycloneDDS><Domain><General><Interfaces><NetworkInterface name="lo" autodetermine="false"/>'
    xml += '<NetworkInterface name="enp1s0"/></Interfaces></General></Domain></CycloneDDS>'
    assert pinned_interfaces(xml) == "lo,enp1s0"
    path = tmp_path / "dds.xml"
    path.write_text(xml)
    assert pinned_interfaces(str(path)) == "lo,enp1s0" and pinned_interfaces(f"file://{path}") == "lo,enp1s0"
    monkeypatch.setenv("CYCLONEDDS_URI", xml)
    assert pinned_interfaces("") == "lo,enp1s0"
    monkeypatch.delenv("CYCLONEDDS_URI")
    assert pinned_interfaces("") == "" and pinned_interfaces(str(tmp_path / "missing.xml")) == ""


# --- uplink: OperatorState.preview ----------------------------------------------------------


def test_preview_rides_next_to_the_main_skeleton():
    record = tcp.build_operator_record(
        _joints(0.0),
        valid_mask=ALL_VALID_MASK,
        timestamp_ns=42,
        head=((0.0, 0.0, 1.7), (1.0, 0.0, 0.0, 0.0)),
        teleop_state=types.TeleopState.PAUSED,
        preview_joints=_joints(5.0),
        preview_head=((0.0, 0.0, 1.6), (0.0, 1.0, 0.0, 0.0)),
        preview_valid_mask=ALL_VALID_MASK,
    )
    state = tcp.decode_operator_payload(_payload(record), timestamp=1.0)
    assert state.connected and len(state.body_joints) == JOINT_COUNT
    assert state.body_joints[0].position_m == pytest.approx((0.0, 0.2, 0.3))
    assert state.preview is not None and len(state.preview.body_joints) == JOINT_COUNT
    assert state.preview.body_joints[0].position_m == pytest.approx((5.0, 0.2, 0.3))
    assert state.preview.head.valid and state.preview.head.quat_wxyz == pytest.approx((0.0, 1.0, 0.0, 0.0))
    assert state.head.position_m == pytest.approx((0.0, 0.0, 1.7))


def test_preview_passes_through_the_joint_adapter():
    record = tcp.build_operator_record(
        _joints(), ALL_VALID_MASK, 1, preview_joints=_joints(), preview_valid_mask=ALL_VALID_MASK
    )
    state = tcp.decode_operator_payload(
        _payload(record), timestamp=0.0, body_joint_adapter=lambda name, q: (q[1], q[0], q[2], q[3])
    )
    assert state.body_joints[3].quat_wxyz == pytest.approx((0.0, 1.0, 0.0, 0.0))
    assert state.preview.body_joints[3].quat_wxyz == pytest.approx((0.0, 1.0, 0.0, 0.0))


def test_preview_only_record_is_not_a_skeleton():
    record = tcp.build_operator_record(
        None,
        valid_mask=0,
        timestamp_ns=77,
        teleop_state=types.TeleopState.STOPPED,
        preview_joints=_joints(1.0),
        preview_valid_mask=ALL_VALID_MASK,
    )
    state = tcp.decode_operator_payload(_payload(record), timestamp=2.0)
    assert state is not None and state.connected
    assert state.body_joints == () and not state.head.valid
    assert state.left_hand is None and state.right_hand is None
    assert state.teleop_state is types.TeleopState.STOPPED and state.source_timestamp_ns == 77
    assert len(state.preview.body_joints) == JOINT_COUNT


def test_record_without_preview_decodes_as_before():
    record = tcp.build_operator_record(_joints(), ALL_VALID_MASK, 1)
    assert tcp.decode_operator_payload(_payload(record), timestamp=0.0).preview is None


def test_preview_with_a_wrong_joint_count_is_ignored(monkeypatch):
    with pytest.raises(ValueError):
        tcp.build_operator_record(_joints(), ALL_VALID_MASK, 1, preview_joints=_joints()[:5])
    with pytest.raises(ValueError):
        tcp.build_operator_record(None, 0, 1)

    # A sender that gets it wrong anyway: let the builder write a short preview.
    append_tracking = tcp._append_tracking

    def lenient(builder, joints, *args, **kwargs):
        with monkeypatch.context() as patch:
            patch.setattr(tcp, "BODY_JOINT_COUNT", len(joints))
            return append_tracking(builder, joints, *args, **kwargs)

    monkeypatch.setattr(tcp, "_append_tracking", lenient)
    short = tcp.build_operator_record(_joints(), ALL_VALID_MASK, 1, preview_joints=_joints()[:5])
    alone = tcp.build_operator_record(None, 0, 1, preview_joints=_joints()[:5])
    monkeypatch.undo()
    state = tcp.decode_operator_payload(_payload(short), timestamp=0.0)
    assert state is not None and state.preview is None and len(state.body_joints) == JOINT_COUNT
    assert tcp.decode_operator_payload(_payload(alone), timestamp=0.0) is None


# --- downlink server: inbound Hello / StreamControl, preview --------------------------------


def _inbound(server, *records, greeted=False):
    reader = RecordReader(max_payload_bytes=UPLINK_MAX_PAYLOAD_BYTES)
    return server._read_inbound(reader, b"".join(records), greeted)


def test_silent_headset_keeps_the_defaults():
    server = _attached_server(send_calibration=False)
    assert server.peer is None and server.stream_request == StreamRequest()
    assert server.stream_requested(VideoStream.EYES_STEREO) and not server.stream_requested(VideoStream.HEAD_RGB)


def test_inbound_hello_then_stream_control():
    server = _attached_server(send_calibration=False)
    hello = frame_payload(build_uplink_hello_payload(seq=0, sender="headset"))
    control = frame_payload(build_stream_control_payload(StreamRequest(eyes=False, head_rgb=True), seq=1))
    assert _inbound(server, hello, control) == (True, None)
    assert server.peer.protocol_major == PROTOCOL_MAJOR and server.peer.sender == "headset"
    assert not server.stream_requested(VideoStream.EYES_STEREO) and server.stream_requested(VideoStream.HEAD_RGB)
    server._attach_client()  # the next connection starts from the defaults
    assert server.peer is None and server.stream_request == StreamRequest()


def test_inbound_first_record_must_be_a_hello():
    control = frame_payload(build_stream_control_payload(StreamRequest(eyes=False), seq=0))
    server = _attached_server(send_calibration=False)
    greeted, reason = _inbound(server, control)
    assert not greeted and "STREAM_CONTROL" in reason and server.stream_request == StreamRequest()
    greeted, reason = _inbound(_attached_server(), b"VRL2" + bytes(12))
    assert not greeted and "protocol 2" in reason


def test_inbound_unknown_records_after_the_hello_are_ignored():
    server = _attached_server(send_calibration=False)
    request = frame_payload(build_calibration_request_payload(seq=1))
    assert _inbound(server, request, greeted=True) == (True, None)
    assert server.stream_request == StreamRequest()


def test_stream_turned_back_on_restarts_with_a_keyframe():
    server = _attached_server(send_calibration=False)
    assert server.consume_keyframe_request() is True
    server.send_video(b"key", is_key=True, width=64, height=48, wall_ns=1, sim_ns=0)
    server._apply_request(StreamRequest(eyes=False))
    assert server.consume_keyframe_request() is False
    server._apply_request(StreamRequest(eyes=True))
    assert server.consume_keyframe_request() is True and server.consume_keyframe_request() is False
    server.send_video(b"delta", is_key=False, width=64, height=48, wall_ns=2, sim_ns=0)  # dropped: no key yet
    server.send_video(b"key2", is_key=True, width=64, height=48, wall_ns=3, sim_ns=0)
    frames = [decode_video_frame(p).data for p in _drain(server)]
    assert frames == [b"key", b"key2"]


def test_head_stream_request_asks_for_a_keyframe():
    server = _attached_server(send_calibration=False)
    assert server.consume_keyframe_request(VideoStream.HEAD_RGB) is True  # first sight of the stream
    assert server.consume_keyframe_request(VideoStream.HEAD_RGB) is False
    server._apply_request(StreamRequest(head_rgb=True))
    assert server.consume_keyframe_request(VideoStream.HEAD_RGB) is True


def test_send_preview_follows_the_calibration():
    server = _attached_server()
    server.set_calibration(CAL)
    server.send_preview(PREVIEW)
    server.send_preview(PREVIEW)
    packets = _drain(server)
    assert [p.kind for p in packets] == [DownlinkKind.CALIBRATION] + [DownlinkKind.RETARGET_PREVIEW] * 2
    assert [p.seq for p in packets] == [1, 2, 3] and packets[1].wall_ns == PREVIEW.stamp_ns
    assert decode_retarget_preview(packets[2]).joints == pytest.approx(PREVIEW.joints)
    assert server.previews_sent == 2
    idle = DownlinkTcpServer()
    idle.send_preview(PREVIEW)  # no client: dropped
    assert idle.previews_sent == 0


def test_stream_control_over_a_socket_and_a_rejected_first_record():
    server = DownlinkTcpServer(host="127.0.0.1", port=0, send_calibration=False)
    server.start()
    try:
        with socket.create_connection(("127.0.0.1", server.port), timeout=5.0) as conn:
            conn.sendall(frame_payload(build_uplink_hello_payload(seq=0)))
            conn.sendall(frame_payload(build_stream_control_payload(StreamRequest(eyes=False, head_rgb=True), seq=1)))
            assert _wait(lambda: server.stream_request == StreamRequest(eyes=False, head_rgb=True))
            assert server.peer is not None and server.protocol_errors == 0
        assert _wait(lambda: not server.client_connected)
        assert server.stream_request == StreamRequest()

        with socket.create_connection(("127.0.0.1", server.port), timeout=5.0) as conn:
            conn.settimeout(5.0)
            conn.sendall(frame_payload(build_stream_control_payload(StreamRequest(), seq=0)))
            received = b""
            while True:  # the server's Hello, then EOF
                chunk = conn.recv(4096)
                if not chunk:
                    break
                received += chunk
        assert parse_downlink(RecordReader().feed(received)[0]).kind is DownlinkKind.HELLO
        assert server.protocol_errors == 1
    finally:
        server.stop()


# --- calibration server: always answers ------------------------------------------------------


def test_unavailable_reason_mapping(tmp_path):
    R = CalibrationUnavailableReason
    assert unavailable_reason(schema.CalibrationNotConfigured("off")) == (R.NOT_CONFIGURED, "off")
    assert unavailable_reason(schema.CalibrationNotReady("wait")) == (R.NOT_READY, "wait")
    missing = tmp_path / "cal.yaml"
    with pytest.raises(FileNotFoundError) as caught:
        missing.read_text()
    reason, detail = unavailable_reason(caught.value)
    assert reason is R.FILE_MISSING and detail == "cal.yaml does not exist"  # no directory of this PC on the wire
    assert unavailable_reason(schema.CalibrationError("bad field"))[0] is R.FILE_INVALID
    assert unavailable_reason(KeyError("left"))[0] is R.FILE_INVALID
    assert unavailable_reason(RuntimeError("secret path"))[0:2] == (R.UNKNOWN, "RuntimeError")
    assert len(unavailable_reason(schema.CalibrationError("x" * 500))[1]) == 200


def test_server_without_a_source_answers_not_configured():
    provider = not_configured_provider("calibration is disabled")
    with CalibrationServer(provider, host="127.0.0.1", port=0, request_timeout=1.0) as server:
        with pytest.raises(CalibrationUnavailable) as caught:
            request_calibration("127.0.0.1", server.port)
    assert caught.value.reason is CalibrationUnavailableReason.NOT_CONFIGURED
    assert caught.value.detail == "calibration is disabled"
    assert isinstance(caught.value, schema.CalibrationError)  # callers that catch the base class keep working
    assert (server.served_count, server.failed_count, server.unavailable_count) == (0, 1, 1)


def test_server_reports_not_ready_and_a_missing_file(tmp_path):
    latest = LatestValueProvider()
    with CalibrationServer(latest, host="127.0.0.1", port=0, request_timeout=1.0) as server:
        with pytest.raises(CalibrationUnavailable) as caught:
            request_calibration("127.0.0.1", server.port)
        assert caught.value.reason is CalibrationUnavailableReason.NOT_READY
        latest.set(CAL)
        assert request_calibration("127.0.0.1", server.port)["image_width"] == 320

    def missing_file():
        return (tmp_path / "igris_c_eyes_stereo.yaml").read_text()

    with CalibrationServer(missing_file, host="127.0.0.1", port=0, request_timeout=1.0) as server:
        with pytest.raises(CalibrationUnavailable) as caught:
            request_calibration("127.0.0.1", server.port)
    assert caught.value.reason is CalibrationUnavailableReason.FILE_MISSING
    assert "igris_c_eyes_stereo.yaml does not exist" in caught.value.detail


def test_a_served_calibration_is_unchanged():
    with CalibrationServer(static_provider(CAL), host="127.0.0.1", port=0, request_timeout=1.0) as server:
        assert request_calibration("127.0.0.1", server.port)["left"]["fx"] == pytest.approx(CAL["left"]["fx"])
    assert (server.served_count, server.failed_count, server.unavailable_count) == (1, 0, 0)


# --- beacon -----------------------------------------------------------------------------------


def test_beacon_sender_broadcasts_the_announcement():
    info = BeaconInfo(name="pc-1", source=SourceKind.ROBOT, downlink_port=9100, calibration_port=9101, uplink_port=9102)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as listener:
        listener.bind(("127.0.0.1", 0))
        listener.settimeout(5.0)
        port = listener.getsockname()[1]
        with BeaconSender(info, port=port, period_s=0.05, addresses=("127.0.0.1",)) as sender:
            datagrams = [listener.recvfrom(2048)[0] for _ in range(2)]
        assert sender.sent >= 2
    packets = [parse_downlink(RecordReader().feed(d)[0]) for d in datagrams]
    assert [p.kind for p in packets] == [DownlinkKind.BEACON] * 2 and packets[1].seq == packets[0].seq + 1
    assert decode_beacon(packets[0]) == info and packets[0].wall_ns > 0


def test_beacon_sender_without_a_target_sends_nothing():
    sender = BeaconSender(BeaconInfo(name="x"), addresses=())
    assert sender.send_once() == 0  # not started
    with pytest.raises(ValueError):
        BeaconSender(BeaconInfo(name="x"), period_s=0.0)


def test_broadcast_addresses_skip_the_loopback():
    found = broadcast_addresses()
    assert all(name != "lo" and address.count(".") == 3 for name, address in found)
    assert broadcast_addresses(("no-such-interface",)) == []


# --- config -----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "mode"),
    [(True, "on"), (False, "off"), ("on", "on"), ("off", "off"), ("request", "request"), (" Request ", "request")],
)
def test_head_rgb_enable_values(value, mode):
    assert config.parse_head_rgb_mode(value) == mode


def test_head_rgb_enable_rejects_other_values():
    with pytest.raises(config.ConfigError):
        config.parse_head_rgb_mode("auto")


def test_config_sections_of_3_1():
    pytest.importorskip("yaml")
    raw = {
        "eyes_stereo": {"resolution": [1280, 480], "fps": 30},
        "head_rgb": {"enable": True},
        "beacon": {"enable": False, "port": 9203, "period_s": 0.5, "name": "bench", "interfaces": ["enp1s0"]},
        "signals": {"retarget_preview": "none"},
        "dds": {"namespace": "igris_c_x", "topics": {"retarget_preview": "teleop/other"}},
    }
    cfg = stream_config.build_pump_config(raw)
    assert cfg.head_rgb.mode == "on"
    assert (cfg.beacon.enable, cfg.beacon.port, cfg.beacon.period_s) == (False, 9203, 0.5)
    assert cfg.beacon.name == "bench" and cfg.beacon.interfaces == ("enp1s0",)
    assert cfg.signals.retarget_preview == "none" and cfg.dds.topics.retarget_preview == "teleop/other"
    default = stream_config.build_pump_config({"dds": {"namespace": "igris_c_x"}})
    assert default.head_rgb.mode == "request" and default.beacon.enable and default.beacon.port == 9103
    assert default.signals.retarget_preview == "none"  # a config without the key relays nothing
