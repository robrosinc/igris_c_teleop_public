"""DownlinkTcpServer: Hello first, record order, calibration-once, keyframe gate."""

import numpy as np

from igris_c_teleop.link.calibration import ideal
from igris_c_teleop.link.messages import (
    PROTOCOL_MAJOR,
    DownlinkKind,
    RecordReader,
    RobotStateSample,
    SignalsSample,
    SourceKind,
    VideoStream,
    decode_calibration,
    decode_hello,
    decode_state,
    decode_video_frame,
    parse_downlink,
)
from igris_c_teleop.link.messages.robot_state import vector
from igris_c_teleop.link.network.tcp_server import DownlinkTcpServer

CAL = ideal.ideal_stereo_from_fovy(320, 240, 90.0, 14.0, 52.152)


def _attached_server(**kwargs) -> DownlinkTcpServer:
    server = DownlinkTcpServer(**kwargs)
    server._attach_client()  # simulate an attached client without sockets
    return server


def _drain(server, *, keep_hello: bool = False):
    reader = RecordReader()
    out = []
    while not server._queue.empty():
        out.extend(parse_downlink(p) for p in reader.feed(server._queue.get_nowait()))
    if not keep_hello:
        assert out and out[0].kind is DownlinkKind.HELLO and out[0].seq == 0
        out = out[1:]
    return out


def test_hello_is_the_first_record_of_every_connection():
    server = _attached_server(send_calibration=False)
    server.send_state(wall_ns=1, signals=SignalsSample())
    packets = _drain(server, keep_hello=True)
    assert [p.kind for p in packets] == [DownlinkKind.HELLO, DownlinkKind.STATE]
    assert decode_hello(packets[0]).check().protocol_major == PROTOCOL_MAJOR
    server._attach_client()  # the next headset gets its own Hello, seq restarts
    packets = _drain(server, keep_hello=True)
    assert [(p.kind, p.seq) for p in packets] == [(DownlinkKind.HELLO, 0)]


def test_non_key_video_is_dropped_until_the_first_keyframe():
    server = _attached_server(send_calibration=False)
    server.send_video(b"delta", is_key=False, width=64, height=48, wall_ns=1, sim_ns=0)
    assert _drain(server) == []
    server.send_video(b"key", is_key=True, width=64, height=48, wall_ns=2, sim_ns=0)
    server.send_video(b"delta2", is_key=False, width=64, height=48, wall_ns=3, sim_ns=0)
    envs = _drain(server, keep_hello=True)
    assert [e.kind for e in envs] == [DownlinkKind.VIDEO_FRAME] * 2
    assert [decode_video_frame(e).data for e in envs] == [b"key", b"delta2"]
    assert [e.seq for e in envs] == [1, 2]


def test_calibration_once_then_state_and_video_share_stamps():
    server = _attached_server()
    server.set_calibration(CAL)
    state = RobotStateSample(body_actual=vector(np.zeros(31), 77))
    sig = SignalsSample(recording=True, source=SourceKind.ISAAC)
    kwargs = dict(width=64, height=48, robot_state=state, signals=sig)
    server.send_video(b"key", is_key=True, wall_ns=2_000_000_003, sim_ns=42, **kwargs)
    server.send_video(b"delta", is_key=False, wall_ns=2_000_000_004, sim_ns=43, **kwargs)
    envs = _drain(server)
    kinds = [e.kind for e in envs]
    assert kinds == [
        DownlinkKind.CALIBRATION,
        DownlinkKind.STATE,
        DownlinkKind.VIDEO_FRAME,
        DownlinkKind.STATE,
        DownlinkKind.VIDEO_FRAME,
    ]
    assert [e.seq for e in envs] == list(range(1, 6))
    assert decode_calibration(envs[0])["image_width"] == 320
    assert {(e.wall_ns, e.sim_ns) for e in envs[1:3]} == {(2_000_000_003, 42)}
    assert {(e.wall_ns, e.sim_ns) for e in envs[3:]} == {(2_000_000_004, 43)}
    robot_state, signals = decode_state(envs[1])
    assert robot_state.body_actual.stamp_ns == 77 and signals == sig


def test_nothing_is_queued_without_a_client():
    server = DownlinkTcpServer(send_calibration=False)
    server.send_video(b"key", is_key=True, width=64, height=48, wall_ns=1, sim_ns=0, signals=SignalsSample())
    assert server._queue is None and not server.client_connected


def test_backlog_over_limit_detaches_the_client():
    server = _attached_server(send_calibration=False, max_queue_bytes=64)
    server.send_video(b"k" * 200, is_key=True, width=64, height=48, wall_ns=1, sim_ns=0)
    records = []
    while not server._queue.empty():
        records.append(server._queue.get_nowait())
    assert records[-1] == b""  # detach sentinel follows the oversized record


def test_each_stream_waits_for_its_own_keyframe_and_head_frames_carry_no_state():
    server = _attached_server(send_calibration=False)
    head = dict(width=640, height=480, stream_id=VideoStream.HEAD_RGB)
    stereo = dict(width=64, height=48, signals=SignalsSample())
    server.send_video(b"h-delta", is_key=False, wall_ns=1, **head)  # dropped: head has no IDR yet
    server.send_video(b"s-key", is_key=True, wall_ns=2, **stereo)
    server.send_video(b"h-delta2", is_key=False, wall_ns=3, **head)  # still dropped despite the stereo IDR
    server.send_video(b"h-key", is_key=True, wall_ns=4, **head)
    server.send_video(b"s-delta", is_key=False, wall_ns=5, **stereo)
    server.send_video(b"h-delta3", is_key=False, wall_ns=6, **head)
    envs = _drain(server)
    kinds = [e.kind for e in envs]
    assert kinds == [
        DownlinkKind.STATE,
        DownlinkKind.VIDEO_FRAME,  # stereo frame with its state
        DownlinkKind.VIDEO_FRAME,  # head key frame, no state
        DownlinkKind.STATE,
        DownlinkKind.VIDEO_FRAME,
        DownlinkKind.VIDEO_FRAME,
    ]
    assert [e.seq for e in envs] == list(range(1, 7))
    frames = [decode_video_frame(e) for e in envs if e.kind is DownlinkKind.VIDEO_FRAME]
    assert [(f.stream_id, f.data) for f in frames] == [
        (VideoStream.EYES_STEREO, b"s-key"),
        (VideoStream.HEAD_RGB, b"h-key"),
        (VideoStream.EYES_STEREO, b"s-delta"),
        (VideoStream.HEAD_RGB, b"h-delta3"),
    ]
    assert [(f.width, f.height) for f in frames if f.stream_id is VideoStream.HEAD_RGB] == [(640, 480)] * 2


def test_keyframe_requests_are_per_stream_and_renewed_per_connection():
    server = DownlinkTcpServer(send_calibration=False)
    assert not server.consume_keyframe_request()  # no client yet
    server._attach_client()
    assert server.consume_keyframe_request() and not server.consume_keyframe_request()
    # A stream that first appears during a connection is owed an IDR once as well.
    assert server.consume_keyframe_request(VideoStream.HEAD_RGB) and not server.consume_keyframe_request(
        VideoStream.HEAD_RGB
    )
    server._attach_client()  # the next headset: both known streams owe an IDR again
    assert server.consume_keyframe_request(VideoStream.HEAD_RGB) and server.consume_keyframe_request(
        VideoStream.EYES_STEREO
    )
    assert not server.consume_keyframe_request(VideoStream.HEAD_RGB)
    assert server.connections == 2
