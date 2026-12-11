"""Downlink server (vr_link protocol 3): one headset at a time, framed packets in order.

The PC is the TCP server and the headset connects (port 9100). Everything the
headset needs arrives on this one socket as ``frame_payload(Packet)``
records:

* ``Hello`` first on every connection (protocol version of this build);
* ``Calibration`` once per connection, before the first other record;
* per stereo video frame ``State`` -> ``VideoFrame`` with the same
  ``wall_ns``/``sim_ns`` and consecutive ``seq``;
* optionally a second video stream (``VideoFrame.stream = HeadRgb``) whose
  records interleave with the above and carry no State record;
* ``RetargetPreview`` records (3.1) whenever the producer has a preview result.

A 3.0 headset sends nothing on this connection, so its protocol version is not
checked here: it sees a mismatch in the ``Hello``. A 3.1 headset sends its own
``Hello`` and then ``StreamControl`` records (uplink packets) saying which video
streams it wants; the newest one applies until the connection ends
(:meth:`DownlinkTcpServer.stream_requested`). A first inbound record that is not
a ``Hello`` of this protocol major closes the connection with an error log.

Delivery rules: records queued while no client is attached are dropped; video
records of a stream are dropped until that stream's first key frame of a
connection; nothing is dropped mid-stream; a client that falls behind
``max_queue_bytes`` is disconnected. ``send_*`` never block on the network - a
writer thread drains the per-connection queue. The two records of a stereo
frame are queued under one lock, so a head frame never lands between them.
"""

from __future__ import annotations

import logging
import queue
import select
import socket
import threading
from typing import Any, Dict, Mapping, Optional, Set

from ..messages.calibration import build_calibration_payload
from ..messages.downlink import build_hello_payload
from ..messages.framing import (
    DOWNLINK_MAX_PAYLOAD_BYTES,
    PROTOCOL_MAJOR,
    UPLINK_MAX_PAYLOAD_BYTES,
    FramingError,
    HelloInfo,
    RecordReader,
    frame_payload,
)
from ..messages.preview import build_retarget_preview_payload
from ..messages.robot_state import RobotStateSample
from ..messages.signals import SignalsSample
from ..messages.state import build_state_payload
from ..messages.teleop_dds import RetargetPreviewSample
from ..messages.uplink import StreamRequest, UplinkKind, decode_stream_control, decode_uplink_hello, parse_uplink
from ..messages.video import VideoStream, build_video_frame_payload
from ..utils.clocks import wall_ns as now_wall_ns

logger = logging.getLogger(__name__)

_ACCEPT_POLL_SEC = 0.5
_QUEUE_POLL_SEC = 0.5


class DownlinkTcpServer:
    """Accepts one headset at a time and pushes downlink records to it."""

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = 9100,
        *,
        send_calibration: bool = True,
        max_queue_bytes: int = 64 * 1024 * 1024,
    ) -> None:
        self._host = host
        self._port = port
        self._send_calibration = send_calibration
        self._max_queue_bytes = max_queue_bytes

        self._lock = threading.Lock()
        self._calibration: Optional[Mapping[str, Any]] = None
        self._queue: Optional["queue.Queue[bytes]"] = None
        self._queued_bytes = 0
        # Per stream_id; a stream absent from the dict is still awaiting its key frame.
        self._awaiting_keyframe: Dict[int, bool] = {}
        self._sequence = 0
        self._connected = False
        self._calibration_sent = False
        self.connections = 0
        # What the connected headset asked for (StreamControl); the defaults for a headset that sends nothing.
        self._request = StreamRequest()
        self._peer: Optional[HelloInfo] = None
        self.protocol_errors = 0
        self.previews_sent = 0

        # Streams that have ever asked (consume_keyframe_request) or sent, and the
        # ones still owed an IDR for the current connection.
        self._known_streams: Set[int] = set()
        self._keyframe_pending: Set[int] = set()
        self._stop_requested = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._server_socket: Optional[socket.socket] = None

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> None:
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((self._host, self._port))
        server.listen(1)
        server.settimeout(_ACCEPT_POLL_SEC)
        self._port = server.getsockname()[1]  # resolves port 0 (tests)
        self._server_socket = server
        self._thread = threading.Thread(target=self._run, name="downlink-tcp-server", daemon=True)
        self._thread.start()
        logger.info("Downlink listening on %s:%d", self._host, self._port)

    def stop(self) -> None:
        self._stop_requested.set()
        if self._thread is not None:
            self._thread.join(timeout=10.0)
        if self._server_socket is not None:
            self._server_socket.close()

    def __enter__(self) -> "DownlinkTcpServer":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()

    # -- sender API ----------------------------------------------------------

    @property
    def port(self) -> int:
        return self._port

    @property
    def client_connected(self) -> bool:
        with self._lock:
            return self._connected

    @property
    def peer(self) -> Optional[HelloInfo]:
        """The connected headset's ``Hello``; None for a 3.0 headset (it sends none here) and while disconnected."""

        with self._lock:
            return self._peer

    @property
    def stream_request(self) -> StreamRequest:
        with self._lock:
            return self._request

    def stream_requested(self, stream_id: int = VideoStream.EYES_STEREO) -> bool:
        """Whether the connected headset wants ``stream_id`` (the ``StreamControl`` defaults until it says so)."""

        with self._lock:
            return self._request.head_rgb if int(stream_id) == VideoStream.HEAD_RGB else self._request.eyes

    def consume_keyframe_request(self, stream_id: int = VideoStream.EYES_STEREO) -> bool:
        """True once per stream per new connection: that stream's encoder should emit an IDR next.

        A stream that first asks while a client is attached is owed an IDR too.
        """

        stream_id = int(stream_id)
        with self._lock:
            is_new = stream_id not in self._known_streams
            self._known_streams.add(stream_id)
            if stream_id in self._keyframe_pending:
                self._keyframe_pending.discard(stream_id)
                return True
            return is_new and self._connected

    def set_calibration(self, cal: Mapping[str, Any]) -> None:
        """Store the calibration sent once per connection before any other record."""

        # Build once to validate early; the per-connection record is rebuilt with its seq.
        build_calibration_payload(cal)
        with self._lock:
            self._calibration = dict(cal)

    def send_video(
        self,
        access_unit: bytes,
        *,
        is_key: bool,
        width: int,
        height: int,
        wall_ns: int,
        sim_ns: int = 0,
        robot_state: Optional[RobotStateSample] = None,
        signals: Optional[SignalsSample] = None,
        stream_id: int = VideoStream.EYES_STEREO,
    ) -> None:
        """Queue [Calibration once] -> State -> VideoFrame for one frame of ``stream_id``.

        The State record belongs to the stereo stream; callers pass neither
        ``robot_state`` nor ``signals`` for a secondary stream. Each stream is
        gated on its own first key frame.
        """

        if len(access_unit) > DOWNLINK_MAX_PAYLOAD_BYTES:
            logger.warning(
                "access unit %d bytes exceeds the %d-byte record limit; dropped",
                len(access_unit),
                DOWNLINK_MAX_PAYLOAD_BYTES,
            )
            return
        stream_id = int(stream_id)
        with self._lock:
            if self._queue is None:
                return
            self._known_streams.add(stream_id)
            if self._awaiting_keyframe.get(stream_id, True):
                if not is_key:
                    return
                self._awaiting_keyframe[stream_id] = False
            self._enqueue_calibration_locked()
            self._enqueue_state_locked(wall_ns, sim_ns, robot_state, signals)
            self._enqueue_locked(
                build_video_frame_payload(
                    access_unit,
                    is_key=is_key,
                    width=width,
                    height=height,
                    seq=self._next_sequence_locked(),
                    wall_ns=wall_ns,
                    sim_ns=sim_ns,
                    stream_id=stream_id,
                )
            )
            drop_client = self._queued_bytes > self._max_queue_bytes
        if drop_client:
            logger.warning("Client fell behind (>%d queued bytes); disconnecting it.", self._max_queue_bytes)
            self._detach_client()

    def send_state(
        self,
        *,
        wall_ns: int,
        sim_ns: int = 0,
        robot_state: Optional[RobotStateSample] = None,
        signals: Optional[SignalsSample] = None,
    ) -> None:
        """Queue [Calibration once] -> State without a video frame (state heartbeat).

        Used while the source delivers no frames (NO CAMERA targets, camera
        down): the headset still gets the HUD signals and the robot state. Not
        gated on the first key frame (a State record is self-contained).
        """

        if robot_state is None and signals is None:
            return
        with self._lock:
            if self._queue is None:
                return
            self._enqueue_calibration_locked()
            self._enqueue_state_locked(wall_ns, sim_ns, robot_state, signals)
            drop_client = self._queued_bytes > self._max_queue_bytes
        if drop_client:
            logger.warning("Client fell behind (>%d queued bytes); disconnecting it.", self._max_queue_bytes)
            self._detach_client()

    def send_preview(self, sample: RetargetPreviewSample) -> None:
        """Queue [Calibration once] -> RetargetPreview (the producer's preview result, display only)."""

        with self._lock:
            if self._queue is None:
                return
            self._enqueue_calibration_locked()
            self._enqueue_locked(
                build_retarget_preview_payload(
                    sample, seq=self._next_sequence_locked(), wall_ns=int(sample.stamp_ns) or now_wall_ns()
                )
            )
            self.previews_sent += 1

    # -- internals -----------------------------------------------------------

    def _enqueue_calibration_locked(self) -> None:
        if not self._send_calibration or self._calibration is None or self._calibration_sent:
            return
        self._calibration_sent = True
        self._enqueue_locked(
            build_calibration_payload(self._calibration, seq=self._next_sequence_locked(), wall_ns=now_wall_ns())
        )

    def _enqueue_state_locked(
        self, wall_ns: int, sim_ns: int, robot_state: Optional[RobotStateSample], signals: Optional[SignalsSample]
    ) -> None:
        if robot_state is None and signals is None:
            return
        self._enqueue_locked(
            build_state_payload(robot_state, signals, seq=self._next_sequence_locked(), wall_ns=wall_ns, sim_ns=sim_ns)
        )

    def _next_sequence_locked(self) -> int:
        sequence = self._sequence
        self._sequence += 1
        return sequence

    def _enqueue_locked(self, payload: bytes) -> None:
        if self._queue is None:
            return
        record = frame_payload(payload)
        self._queue.put(record)
        self._queued_bytes += len(record)

    def _attach_client(self) -> None:
        """Fresh per-connection state: new queue, Hello as seq 0, every known stream owes an IDR."""

        with self._lock:
            self._queue = queue.Queue()
            self._queued_bytes = 0
            self._sequence = 0
            self._awaiting_keyframe = {}
            self._calibration_sent = False
            self._connected = True
            self.connections += 1
            self._request = StreamRequest()
            self._peer = None
            self._keyframe_pending = set(self._known_streams)
            self._enqueue_locked(build_hello_payload(seq=self._next_sequence_locked(), wall_ns=now_wall_ns()))

    def _detach_client(self) -> None:
        with self._lock:
            if self._queue is not None:
                self._queue.put(b"")  # sentinel: writer closes the connection

    def _run(self) -> None:
        assert self._server_socket is not None
        while not self._stop_requested.is_set():
            try:
                conn, addr = self._server_socket.accept()
            except TimeoutError:
                continue
            except OSError:
                break

            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            logger.info("Headset connected from %s:%d", addr[0], addr[1])
            self._attach_client()
            try:
                self._writer_loop(conn)
            finally:
                with self._lock:
                    self._queue = None
                    self._queued_bytes = 0
                    self._connected = False
                    self._request = StreamRequest()
                    self._peer = None
                conn.close()
                logger.info("Connection closed. Waiting for next headset...")

    def _apply_request(self, request: StreamRequest) -> None:
        with self._lock:
            previous, self._request = self._request, request
            for stream_id, was, now in (
                (int(VideoStream.EYES_STEREO), previous.eyes, request.eyes),
                (int(VideoStream.HEAD_RGB), previous.head_rgb, request.head_rgb),
            ):
                if now and not was:
                    # A stream that comes (back) on starts with a key frame.
                    self._awaiting_keyframe.pop(stream_id, None)
                    self._keyframe_pending.add(stream_id)
        if request != previous:
            logger.info(
                "Headset stream request: eyes %s, head_rgb %s",
                "on" if request.eyes else "off",
                "on" if request.head_rgb else "off",
            )

    def _read_inbound(self, reader: RecordReader, chunk: bytes, greeted: bool) -> tuple[bool, Optional[str]]:
        """Handle bytes the headset sent; returns ``(greeted, reason to close the connection or None)``."""

        payloads = reader.feed(chunk)
        if not greeted and reader.legacy_magic is not None:
            return greeted, (
                f"the headset sends protocol 2 records ({reader.legacy_magic}); this side needs protocol "
                f"{PROTOCOL_MAJOR} (update the headset app)"
            )
        for payload in payloads:
            try:
                packet = parse_uplink(payload)
            except FramingError as error:
                if not greeted:
                    return greeted, f"the first record is unparsable, not a Hello ({error})"
                continue
            if not greeted:
                if packet.kind is not UplinkKind.HELLO:
                    return greeted, f"the first record is {packet.kind.name}, not a Hello"
                try:
                    hello = decode_uplink_hello(packet).check()
                except FramingError as error:
                    return greeted, str(error)
                greeted = True
                with self._lock:
                    self._peer = hello
                logger.info(
                    "Headset protocol %d.%d (%s)",
                    hello.protocol_major,
                    hello.protocol_minor,
                    hello.sender or "no sender",
                )
            elif packet.kind is UplinkKind.STREAM_CONTROL:
                try:
                    self._apply_request(decode_stream_control(packet))
                except Exception:  # unverifiable buffer: keep the current request
                    logger.warning("Dropping an undecodable StreamControl record.", exc_info=True)
        return greeted, None

    def _writer_loop(self, conn: socket.socket) -> None:
        reader = RecordReader(max_payload_bytes=UPLINK_MAX_PAYLOAD_BYTES)
        greeted = False
        # This side's Hello (queued on attach) goes out before anything the headset sent is judged, so a headset
        # that is turned away below still learns the PC's version.
        with self._lock:
            record_queue = self._queue
        try:
            hello = record_queue.get_nowait() if record_queue is not None else b""
        except queue.Empty:
            hello = None
        if hello is not None:
            if hello == b"":
                return
            try:
                conn.sendall(hello)
            except OSError as exc:
                logger.info("Client disconnected: %s", exc)
                return
            with self._lock:
                self._queued_bytes -= len(hello)
        while not self._stop_requested.is_set():
            # Inbound: EOF, or the headset's Hello and StreamControl records (3.1; a 3.0 headset sends nothing).
            readable, _, _ = select.select([conn], [], [], 0)
            if readable:
                try:
                    inbound = conn.recv(4096)
                except OSError:
                    logger.info("Client connection lost.")
                    return
                if not inbound:
                    logger.info("Client closed the connection.")
                    return
                greeted, reason = self._read_inbound(reader, inbound, greeted)
                if reason is not None:
                    self.protocol_errors += 1
                    logger.error("Closing the downlink connection: %s", reason)
                    return
            with self._lock:
                record_queue = self._queue
            if record_queue is None:
                return
            try:
                record = record_queue.get(timeout=_QUEUE_POLL_SEC)
            except queue.Empty:
                continue
            if record == b"":
                return
            try:
                conn.sendall(record)
            except (BrokenPipeError, ConnectionResetError, OSError) as exc:
                logger.info("Client disconnected: %s", exc)
                return
            with self._lock:
                self._queued_bytes -= len(record)
