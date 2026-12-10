"""Source -> encoder -> downlink server loop over loopback."""

import socket
import threading
import time

import numpy as np
import pytest

from igris_c_teleop.link.calibration import ideal
from igris_c_teleop.link.messages import (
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
from igris_c_teleop.link.network.calibration_server import static_provider
from igris_c_teleop.link.network.tcp_server import DownlinkTcpServer
from igris_c_teleop.link.pipeline.config import EncoderConfig
from igris_c_teleop.link.pipeline.pump import StreamPump
from igris_c_teleop.link.sources import Frame
from igris_c_teleop.link.video.encoder import probe_h264_encoder

pytest.importorskip("av")

W, H = 64, 48
T0 = 1_700_000_000_000_000_000


class FakeSource:
    def __init__(self, count: int) -> None:
        self.count = count
        self.opened = False
        self.closed = False
        self._index = 0

    def open(self):
        self.opened = True

    def close(self):
        self.closed = True

    @property
    def frame_size(self):
        return (W, H)

    def read(self, timeout):
        if self._index >= self.count:
            time.sleep(min(timeout, 0.01))
            return None
        self._index += 1
        pixels = np.full((H, W, 3), self._index * 10, dtype=np.uint8)
        return Frame(
            pixels=pixels,
            pixel_format="rgb24",
            capture_ns=T0 + self._index,
            sim_ns=1000 * self._index,
            index=self._index,
        )


class DownlinkClient:
    """Reads downlink packets; the connection's Hello is checked and consumed on the first read."""

    def __init__(self, conn):
        self.conn = conn
        self.reader = RecordReader()
        self.pending = []
        self.greeted = False

    def _read(self):
        while not self.pending:
            chunk = self.conn.recv(65536)
            if not chunk:
                raise ConnectionError("server closed")
            self.pending.extend(self.reader.feed(chunk))
        return parse_downlink(self.pending.pop(0))

    def next(self):
        if not self.greeted:
            hello = self._read()
            assert hello.kind is DownlinkKind.HELLO and hello.seq == 0
            decode_hello(hello).check()
            self.greeted = True
        return self._read()


@pytest.fixture(scope="module")
def sw_available():
    if not probe_h264_encoder("libx264", W, H):
        pytest.skip("libx264 not available in this PyAV build")


def _encoder_cfg():
    return EncoderConfig(codec="libx264", bitrate=200_000, gop=30, fps=30.0)


def test_pump_sends_calibration_then_state_and_keyframe_video(sw_available):
    source = FakeSource(count=6)
    server = DownlinkTcpServer(host="127.0.0.1", port=0)
    server.start()
    stop = threading.Event()
    cal = ideal.ideal_stereo_from_fovy(W // 2, H, 90.0, 14.0, 52.152)

    def robot_state(frame):
        # Pretend a DDS sample matched this frame: stamp it with the frame time.
        return RobotStateSample(body_actual=vector(np.full(31, frame.index, dtype=np.float32), frame.capture_ns))

    def signals(frame):
        return SignalsSample(recording=frame.index % 2 == 0, source=SourceKind.MUJOCO)

    pump = StreamPump(
        source,
        server,
        encoder_cfg=_encoder_cfg(),
        calibration=static_provider(cal),
        read_timeout=0.05,
        robot_state=robot_state,
        signals=signals,
    )
    thread = threading.Thread(target=pump.run, args=(stop,), daemon=True)
    try:
        with socket.create_connection(("127.0.0.1", server.port), timeout=5.0) as conn:
            conn.settimeout(5.0)
            client = DownlinkClient(conn)
            thread.start()
            env = client.next()
            assert env.kind is DownlinkKind.CALIBRATION and env.seq == 1  # right after the Hello
            assert decode_calibration(env)["left"]["fx"] == pytest.approx(cal["left"]["fx"])

            state_env, video_env = client.next(), client.next()
            assert (state_env.kind, video_env.kind) == (DownlinkKind.STATE, DownlinkKind.VIDEO_FRAME)
            assert state_env.seq + 1 == video_env.seq
            assert (state_env.wall_ns, state_env.sim_ns) == (video_env.wall_ns, video_env.sim_ns)
            assert video_env.sim_ns > 0 and video_env.sim_ns % 1000 == 0 and video_env.wall_ns > T0
            frame = decode_video_frame(video_env)
            assert frame.is_key and (frame.width, frame.height) == (W, H)
            assert frame.data[:4] in (b"\x00\x00\x00\x01", b"\x00\x00\x01\x00")
            state, sig = decode_state(state_env)
            assert state.body_actual is not None and state.body_actual.stamp_ns == state_env.wall_ns
            assert sig.source is SourceKind.MUJOCO

            second = [client.next() for _ in range(2)]
            assert [e.kind for e in second] == [DownlinkKind.STATE, DownlinkKind.VIDEO_FRAME]
            assert second[1].seq == video_env.seq + 2
    finally:
        stop.set()
        thread.join(timeout=5.0)
        server.stop()
    assert source.opened and source.closed
    assert pump.frames_sent >= 2


def test_pump_drops_frames_while_no_client(sw_available):
    source = FakeSource(count=3)
    server = DownlinkTcpServer(host="127.0.0.1", port=0, send_calibration=False)
    server.start()
    stop = threading.Event()
    pump = StreamPump(source, server, encoder_cfg=_encoder_cfg(), read_timeout=0.01)
    thread = threading.Thread(target=pump.run, args=(stop,), daemon=True)
    thread.start()
    deadline = time.monotonic() + 5.0
    while pump.frames_dropped_no_client < 3 and time.monotonic() < deadline:
        time.sleep(0.01)
    stop.set()
    thread.join(timeout=5.0)
    server.stop()
    assert pump.frames_dropped_no_client == 3
    assert pump.frames_sent == 0
    assert pump.encoder is None


def test_pump_sends_a_state_heartbeat_while_the_source_has_no_frames():
    source = FakeSource(count=0)
    server = DownlinkTcpServer(host="127.0.0.1", port=0, send_calibration=False)
    server.start()
    stop = threading.Event()
    ticks = []

    def signals_now():
        ticks.append(1)
        return SignalsSample(source=SourceKind.ROBOT, converging=True, arm_hold_left=True)

    pump = StreamPump(
        source,
        server,
        encoder_cfg=_encoder_cfg(),
        read_timeout=1.0,
        robot_state_now=lambda wall_ns: RobotStateSample(body_actual=vector(np.zeros(31, dtype=np.float32), wall_ns)),
        signals_now=signals_now,
        state_heartbeat_hz=50.0,
    )
    assert pump.read_timeout == pytest.approx(0.02)  # capped to the heartbeat period
    thread = threading.Thread(target=pump.run, args=(stop,), daemon=True)
    try:
        with socket.create_connection(("127.0.0.1", server.port), timeout=5.0) as conn:
            conn.settimeout(5.0)
            client = DownlinkClient(conn)
            thread.start()
            state_env = client.next()
            assert state_env.kind is DownlinkKind.STATE and state_env.sim_ns == 0
            state, sig = decode_state(state_env)
            assert sig.converging and sig.arm_hold_left and sig.source is SourceKind.ROBOT
            assert state.body_actual is not None and state.body_actual.stamp_ns == state_env.wall_ns
            t0 = time.monotonic()
            second = client.next()  # a second heartbeat arrives on its own
            assert second.kind is DownlinkKind.STATE and second.seq == state_env.seq + 1
            assert time.monotonic() - t0 < 2.0
    finally:
        stop.set()
        thread.join(timeout=5.0)
        server.stop()
    assert pump.heartbeats_sent >= 2 and pump.frames_sent == 0 and pump.encoder is None


def test_head_rgb_pump_sends_only_tagged_video_records(sw_available):
    source = FakeSource(count=4)
    server = DownlinkTcpServer(host="127.0.0.1", port=0, send_calibration=False)
    server.start()
    stop = threading.Event()
    pump = StreamPump(source, server, encoder_cfg=_encoder_cfg(), read_timeout=0.05, stream_id=VideoStream.HEAD_RGB)
    assert pump.label == "head_rgb"
    thread = threading.Thread(target=pump.run, args=(stop,), daemon=True)
    try:
        with socket.create_connection(("127.0.0.1", server.port), timeout=5.0) as conn:
            conn.settimeout(5.0)
            client = DownlinkClient(conn)
            # The pump drops frames until the accept thread has attached the client;
            # with only 4 frames, start it once the server reports the connection.
            deadline = time.monotonic() + 5.0
            while not server.client_connected and time.monotonic() < deadline:
                time.sleep(0.01)
            assert server.client_connected
            thread.start()
            envs = [client.next() for _ in range(2)]
            assert [e.kind for e in envs] == [DownlinkKind.VIDEO_FRAME] * 2
            frames = [decode_video_frame(e) for e in envs]
            assert all(f.stream_id is VideoStream.HEAD_RGB for f in frames)
            assert frames[0].is_key and (frames[0].width, frames[0].height) == (W, H)
            assert envs[0].seq + 1 == envs[1].seq
    finally:
        stop.set()
        thread.join(timeout=5.0)
        server.stop()
    assert pump.frames_sent >= 2 and pump.heartbeats_sent == 0
