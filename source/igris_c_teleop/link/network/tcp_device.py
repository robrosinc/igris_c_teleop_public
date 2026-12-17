"""VR device backed by tracking data received over a raw TCP socket (the uplink).

The PC is the TCP server and the headset (Unreal) is the client, like on the
downlink, so the headset initiates every connection. The uplink is a
*separate* socket (default port 9102; 9100 is the downlink, 9101 the
calibration channel) so small latency-critical pose packets never queue
behind large video records.

Wire contract (vr_link protocol 3, ``vr_link_uplink.fbs``): framed
``robros.vr.uplink.Packet`` records (:mod:`..messages.framing`, records above
64 KiB are dropped). The first record of a connection is a ``Hello``; a
headset with another ``protocol_major``, or one that still sends protocol 2
(``VRS1``) records, is reported in the log and disconnected. After that every
``OperatorState`` packet is one snapshot of the operator: ``tracking`` (the
24-joint skeleton, the raw HMD pose and the optional per-hand OpenXR
hand-tracking tables: tracked flag, hand-tracking wrist, 26 wrist-relative
keypoints), ``input`` (both controllers: triggers, grips, buttons,
thumbsticks) and ``control`` (teleop state, resume id, record toggle count).
``Packet.time_ns`` is the headset clock of the snapshot.

Control plane (vr_link 3.2): with an :class:`~.uplink_control.UplinkControl` attached, a headset whose ``Hello`` says
3.2 or newer also sends ``ControlRequest`` records here, and the PC answers on the same socket (its ``Hello``, the
catalog, status and results; :mod:`.uplink_control`). To an older headset, or without a control object, the PC writes
nothing on this connection.

Body joints pass through the optional per-joint ``body_joint_adapter`` the
consumer supplies (``None`` = raw wire quaternions). This is where a
retargeting consumer maps the sender's bone-frame convention onto its own (the
producer binds ``uplink.joint_convention.to_ik_convention``).
The head and hand poses are never adapted: the head feeds the separate
head-teleoperation logic and the hands are wrist-relative already.

Coordinate convention: the sender (Unreal) converts poses into the simulation
world frame BEFORE transmission - Z-up right-handed, meters, wxyz quaternions.
If the convention ever changes, the decode functions in this module are the
single seam to adapt on the PC side.

The decode/build helpers are module-level and transport-agnostic.
"""

from __future__ import annotations

import logging
import select
import socket
import threading
import time
from collections.abc import Callable

import flatbuffers
import vr_link_uplink_generated as _fb

from ..messages.control import decode_control_request
from ..messages.framing import (
    PROTOCOL_MAJOR,
    U32_MASK,
    UPLINK_MAX_PAYLOAD_BYTES,
    FramingError,
    HelloInfo,
    RecordReader,
    frame_payload,
)
from ..messages.uplink import UplinkKind, decode_uplink_hello, finish_uplink, parse_uplink
from ..types import (
    BODY_JOINT_NAMES,
    HAND_KEYPOINT_COUNT,
    ControllerInput,
    HandTrackingState,
    PreviewTracking,
    TeleopState,
    TrackedPose,
    VRDevice,
    VRInputState,
)
from .uplink_control import CONTROL_MIN_MINOR, UplinkControl

logger = logging.getLogger(__name__)

_ACCEPT_POLL_SEC = 0.5
_RECV_CHUNK_BYTES = 4096
# A rejected headset reconnects in a loop; repeat the same rejection in the log at most this often.
_REJECT_LOG_INTERVAL_SEC = 10.0

BODY_JOINT_COUNT = len(BODY_JOINT_NAMES)  # 24 (body joints only)
HEAD_VALID_BIT = BODY_JOINT_COUNT  # valid_mask bit 24 in build_operator_record

Pose = tuple[tuple[float, float, float], tuple[float, float, float, float]]
Quat = tuple[float, float, float, float]
# Per-body-joint orientation hook: (schema joint name, wire quaternion wxyz)
# -> quaternion wxyz. Called once per body joint in BODY_JOINT_NAMES order.
BodyJointAdapter = Callable[[str, Quat], Quat]


def _append_controller_input(builder: flatbuffers.Builder, controller: ControllerInput) -> int:
    """Append one ControllerInput table to the builder and return its offset."""

    _fb.ControllerInputStart(builder)
    _fb.ControllerInputAddTrigger(builder, controller.trigger)
    _fb.ControllerInputAddGrip(builder, controller.grip)
    _fb.ControllerInputAddButtonFirst(builder, controller.button_first)
    _fb.ControllerInputAddButtonSecond(builder, controller.button_second)
    _fb.ControllerInputAddButtonThumbstick(builder, controller.button_thumbstick)
    _fb.ControllerInputAddThumbstickX(builder, controller.thumbstick[0])
    _fb.ControllerInputAddThumbstickY(builder, controller.thumbstick[1])
    _fb.ControllerInputAddTracked(builder, bool(controller.tracked))
    return _fb.ControllerInputEnd(builder)


def _append_hand_tracking(builder: flatbuffers.Builder, hand: HandTrackingState) -> int:
    """Append one HandTracking table to the builder and return its offset.

    The keypoint count is taken as given (not validated) so tests can build
    malformed records and exercise the decode-side degradation.
    """

    _fb.HandTrackingStartKeypointsVector(builder, len(hand.keypoints))
    for keypoint in reversed(hand.keypoints):
        _fb.CreatePose(builder, *keypoint.position_m, *keypoint.quat_wxyz, keypoint.valid)
    keypoints_offset = builder.EndVector()

    _fb.HandTrackingStart(builder)
    _fb.HandTrackingAddTracked(builder, hand.tracked)
    # Struct fields must be created inline while their table is being built.
    _fb.HandTrackingAddWrist(
        builder,
        _fb.CreatePose(builder, *hand.wrist.position_m, *hand.wrist.quat_wxyz, hand.wrist.valid),
    )
    _fb.HandTrackingAddKeypoints(builder, keypoints_offset)
    return _fb.HandTrackingEnd(builder)


def _append_tracking(
    builder: flatbuffers.Builder,
    joints: list[Pose],
    valid_mask: int,
    head: Pose,
    left_hand_offset: int | None = None,
    right_hand_offset: int | None = None,
) -> int:
    """Append one Tracking table (24 body joints, head, optional hand tables) and return its offset."""

    if len(joints) != BODY_JOINT_COUNT:
        raise ValueError(f"Expected {BODY_JOINT_COUNT} body joints, got {len(joints)}.")
    # Vectors of structs are written inline, last element first.
    _fb.TrackingStartBodyJointsVector(builder, BODY_JOINT_COUNT)
    for index in reversed(range(BODY_JOINT_COUNT)):
        position, quat = joints[index]
        _fb.CreatePose(builder, *position, *quat, bool(valid_mask & (1 << index)))
    joints_offset = builder.EndVector()

    _fb.TrackingStart(builder)
    _fb.TrackingAddBodyJoints(builder, joints_offset)
    # Struct fields must be created inline while their table is being built.
    head_position, head_quat = head
    _fb.TrackingAddHead(
        builder,
        _fb.CreatePose(builder, *head_position, *head_quat, bool(valid_mask & (1 << HEAD_VALID_BIT))),
    )
    if left_hand_offset is not None:
        _fb.TrackingAddLeftHand(builder, left_hand_offset)
    if right_hand_offset is not None:
        _fb.TrackingAddRightHand(builder, right_hand_offset)
    return _fb.TrackingEnd(builder)


_IDENTITY_POSE: Pose = ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))


def build_operator_record(
    joints: list[Pose] | None,
    valid_mask: int,
    timestamp_ns: int,
    head: Pose = _IDENTITY_POSE,
    left_input: ControllerInput = ControllerInput(),
    right_input: ControllerInput = ControllerInput(),
    left_hand: HandTrackingState | None = None,
    right_hand: HandTrackingState | None = None,
    record_toggle_count: int = 0,
    teleop_state: TeleopState = TeleopState.UNKNOWN,
    resume_count: int = 0,
    seq: int = 0,
    preview_joints: list[Pose] | None = None,
    preview_head: Pose = _IDENTITY_POSE,
    preview_valid_mask: int = 0,
) -> bytes:
    """Pack one framed OperatorState record (tests, the recording converter, any Python-side sender).

    ``valid_mask`` bit i marks body joint i valid; bit 24 marks the head
    slot valid. When ``left_hand``/``right_hand`` are None the hand tables are
    absent from the record. ``resume_count`` goes on the wire as
    ``Control.resume_id``, ``timestamp_ns`` as ``Packet.time_ns``.

    ``preview_joints`` (3.1) adds ``OperatorState.preview`` with its own head
    and valid mask. ``joints=None`` leaves ``tracking`` out: the record a
    Stopped headset sends while it shows a preview.
    """

    if joints is None and preview_joints is None:
        raise ValueError("An OperatorState needs body joints, preview joints or both.")

    builder = flatbuffers.Builder(2048)
    left_offset = _append_controller_input(builder, left_input)
    right_offset = _append_controller_input(builder, right_input)
    left_hand_offset = None if left_hand is None else _append_hand_tracking(builder, left_hand)
    right_hand_offset = None if right_hand is None else _append_hand_tracking(builder, right_hand)

    tracking_offset = (
        None
        if joints is None
        else _append_tracking(builder, joints, valid_mask, head, left_hand_offset, right_hand_offset)
    )
    preview_offset = (
        None if preview_joints is None else _append_tracking(builder, preview_joints, preview_valid_mask, preview_head)
    )

    _fb.InputStart(builder)
    _fb.InputAddLeft(builder, left_offset)
    _fb.InputAddRight(builder, right_offset)
    input_offset = _fb.InputEnd(builder)

    _fb.ControlStart(builder)
    _fb.ControlAddTeleopState(builder, int(TeleopState(teleop_state)))
    _fb.ControlAddResumeId(builder, int(resume_count) & U32_MASK)
    _fb.ControlAddRecordToggleCount(builder, int(record_toggle_count) & U32_MASK)
    control_offset = _fb.ControlEnd(builder)

    _fb.OperatorStateStart(builder)
    if tracking_offset is not None:
        _fb.OperatorStateAddTracking(builder, tracking_offset)
    _fb.OperatorStateAddInput(builder, input_offset)
    _fb.OperatorStateAddControl(builder, control_offset)
    if preview_offset is not None:
        _fb.OperatorStateAddPreview(builder, preview_offset)
    body = _fb.OperatorStateEnd(builder)

    payload = finish_uplink(builder, body, _fb.Message.OperatorState, seq=seq, time_ns=timestamp_ns)
    return frame_payload(payload, UPLINK_MAX_PAYLOAD_BYTES)


def _decoded_tracked_pose(pose, *, quat_wxyz: Quat) -> TrackedPose:
    return TrackedPose(
        position_m=(pose.Px(), pose.Py(), pose.Pz()),
        quat_wxyz=quat_wxyz,
        valid=bool(pose.Valid()),
    )


def _decoded_controller_input(controller) -> ControllerInput:
    """ControllerInput dataclass from a decoded table (defaults when absent)."""

    if controller is None:
        return ControllerInput()
    return ControllerInput(
        trigger=controller.Trigger(),
        grip=controller.Grip(),
        button_first=controller.ButtonFirst(),
        button_second=controller.ButtonSecond(),
        button_thumbstick=controller.ButtonThumbstick(),
        thumbstick=(controller.ThumbstickX(), controller.ThumbstickY()),
        tracked=bool(controller.Tracked()),
    )


def _decoded_hand_tracking(hand) -> HandTrackingState | None:
    """HandTrackingState from a decoded HandTracking table (None when absent).

    A present-but-malformed hand (keypoint count != 26) degrades to
    tracked=False instead of dropping the whole record: the body, head, and
    controller slots in the same record are independently valid, and an
    untracked hand already means "hold the previous finger targets" downstream.

    Hand poses are delivered raw (sim-world wrist, wrist-frame keypoints); the
    body-joint adapter applies to body joints only.
    """

    if hand is None:
        return None
    if hand.KeypointsLength() != HAND_KEYPOINT_COUNT:
        logger.warning(
            "HandTracking with %d keypoints (expected %d); treating as untracked.",
            hand.KeypointsLength(),
            HAND_KEYPOINT_COUNT,
        )
        return HandTrackingState(tracked=False)

    wrist_pose = hand.Wrist()
    if wrist_pose is None:
        wrist = TrackedPose()
    else:
        wrist = _decoded_tracked_pose(
            wrist_pose,
            quat_wxyz=(wrist_pose.Qw(), wrist_pose.Qx(), wrist_pose.Qy(), wrist_pose.Qz()),
        )

    keypoints = []
    for index in range(HAND_KEYPOINT_COUNT):
        pose = hand.Keypoints(index)
        keypoints.append(_decoded_tracked_pose(pose, quat_wxyz=(pose.Qw(), pose.Qx(), pose.Qy(), pose.Qz())))

    return HandTrackingState(tracked=bool(hand.Tracked()), wrist=wrist, keypoints=tuple(keypoints))


def _decoded_body_joints(tracking, body_joint_adapter: BodyJointAdapter | None) -> tuple[TrackedPose, ...]:
    """The 24 body joints of a Tracking table, through ``body_joint_adapter`` when given."""

    body_joints = []
    for index in range(BODY_JOINT_COUNT):
        pose = tracking.BodyJoints(index)
        received_quat = (pose.Qw(), pose.Qx(), pose.Qy(), pose.Qz())
        quat = (
            received_quat if body_joint_adapter is None else body_joint_adapter(BODY_JOINT_NAMES[index], received_quat)
        )
        body_joints.append(_decoded_tracked_pose(pose, quat_wxyz=quat))
    return tuple(body_joints)


def _decoded_head(tracking) -> TrackedPose:
    """The raw HMD pose of a Tracking table (never adapted)."""

    head_pose = tracking.Head()
    if head_pose is None:
        return TrackedPose()
    return _decoded_tracked_pose(head_pose, quat_wxyz=(head_pose.Qw(), head_pose.Qx(), head_pose.Qy(), head_pose.Qz()))


def decode_operator_payload(
    payload: bytes,
    *,
    timestamp: float,
    body_joint_adapter: BodyJointAdapter | None = None,
) -> VRInputState | None:
    """Decode one uplink Packet payload carrying an OperatorState into a :class:`VRInputState`.

    Body joints pass through ``body_joint_adapter`` when given (called with the
    schema joint name and the wire wxyz quaternion, in BODY_JOINT_NAMES order);
    with ``None`` they are returned raw. The head slot is always raw. The
    preview input (3.1, ``OperatorState.preview``) is decoded the same way into
    ``VRInputState.preview``; a record that carries only a preview decodes with
    empty ``body_joints``, and a preview without 24 joints is ignored. Returns
    ``None`` for a packet with another body and on any malformed payload: the
    Python flatbuffers runtime has no verifier API (unlike C++), so a corrupt
    buffer surfaces as an arbitrary decoding exception and the record is
    dropped. An adapter exception drops the record the same way.
    """

    try:
        packet = parse_uplink(payload)
        if packet.kind is not UplinkKind.OPERATOR_STATE:
            return None
        state = packet.body(UplinkKind.OPERATOR_STATE, _fb.OperatorState)
        tracking = state.Tracking()
        joint_count = 0 if tracking is None else tracking.BodyJointsLength()
        preview_table = state.Preview()
        preview = None
        if preview_table is not None and preview_table.BodyJointsLength() == BODY_JOINT_COUNT:
            preview = PreviewTracking(
                body_joints=_decoded_body_joints(preview_table, body_joint_adapter),
                head=_decoded_head(preview_table),
            )
        # A record with only preview input is what a Stopped headset sends: it carries nothing for the robot
        # (empty body_joints), which every consumer of the skeleton already treats as "no skeleton".
        if joint_count != BODY_JOINT_COUNT and (preview is None or joint_count != 0):
            logger.warning("Dropping OperatorState with %d body joints (expected %d).", joint_count, BODY_JOINT_COUNT)
            return None
        has_skeleton = joint_count == BODY_JOINT_COUNT

        controllers = state.Input()
        control = state.Control()
        return VRInputState(
            timestamp=timestamp,
            head=_decoded_head(tracking) if has_skeleton else TrackedPose(),
            body_joints=_decoded_body_joints(tracking, body_joint_adapter) if has_skeleton else (),
            left_input=_decoded_controller_input(None if controllers is None else controllers.Left()),
            right_input=_decoded_controller_input(None if controllers is None else controllers.Right()),
            left_hand=_decoded_hand_tracking(tracking.LeftHand()) if has_skeleton else None,
            right_hand=_decoded_hand_tracking(tracking.RightHand()) if has_skeleton else None,
            connected=True,
            record_toggle_count=0 if control is None else control.RecordToggleCount(),
            teleop_state=TeleopState.UNKNOWN if control is None else TeleopState.from_wire(control.TeleopState()),
            resume_count=0 if control is None else int(control.ResumeId()),
            source_timestamp_ns=int(packet.time_ns),
            preview=preview,
        )
    except Exception:  # unverifiable buffer, see docstring
        logger.warning("Dropping undecodable OperatorState record.", exc_info=True)
        return None


class UplinkTcpServer(VRDevice):
    """Receives the device-fused 24-joint skeleton over a dedicated TCP socket.

    A daemon thread accepts one client at a time, reassembles the framed
    records from the byte stream (resynchronizing on the magic after partial
    or corrupt data), checks the connection's ``Hello`` and keeps only the
    newest ``OperatorState`` payload. ``advance()`` never blocks: it decodes
    the newest payload into a :class:`VRInputState` (through
    ``body_joint_adapter`` when given), reporting ``connected=False`` when no
    client is attached or no record arrived within ``stale_timeout`` seconds.

    With ``control`` given, a 3.2 headset's connection also carries the control plane (:mod:`.uplink_control`):
    requests are queued there whatever the pose stream does, and its writer thread sends the PC's records.
    """

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = 9102,
        stale_timeout: float = 0.5,
        body_joint_adapter: BodyJointAdapter | None = None,
        control: UplinkControl | None = None,
    ) -> None:
        self._host = host
        self._port = port
        self._stale_timeout = stale_timeout
        self._body_joint_adapter = body_joint_adapter
        self.control = control
        self._connections = 0  # number of the newest accepted connection

        self._lock = threading.Lock()
        self._latest_payload: bytes | None = None  # newest OperatorState packet payload
        self._latest_recv_time: float = 0.0
        self._client_attached = False
        self._last_reject: tuple[str, float] = ("", 0.0)
        # Connections closed because of the protocol version (wrong Hello, protocol 2 framing).
        self.rejected_connections = 0

        self._stop_requested = threading.Event()
        self._thread: threading.Thread | None = None
        self._server_socket: socket.socket | None = None

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> None:
        """Bind the listening socket and start the receive thread."""

        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((self._host, self._port))
        server.listen(1)
        server.settimeout(_ACCEPT_POLL_SEC)
        self._server_socket = server
        self._thread = threading.Thread(target=self._run, name="uplink-tcp-server", daemon=True)
        self._thread.start()
        logger.info("Uplink TCP server listening on %s:%d", self._host, self._port)

    def close(self) -> None:
        """Stop the receive thread and close the listening socket."""

        self._stop_requested.set()
        if self._thread is not None:
            self._thread.join(timeout=10.0)
        if self._server_socket is not None:
            self._server_socket.close()

    # -- VRDevice interface --------------------------------------------------

    @property
    def receiving(self) -> bool:
        """Whether a client is attached and a record arrived recently."""

        now = time.monotonic()
        with self._lock:
            return (
                self._client_attached
                and self._latest_payload is not None
                and (now - self._latest_recv_time) <= self._stale_timeout
            )

    def advance(self, dt: float) -> VRInputState:
        del dt  # the device is purely event-driven; dt is unused
        now = time.monotonic()
        with self._lock:
            payload = self._latest_payload
            fresh = self._client_attached and (now - self._latest_recv_time) <= self._stale_timeout

        if payload is None or not fresh:
            return VRInputState(timestamp=now, connected=False)
        state = decode_operator_payload(payload, timestamp=now, body_joint_adapter=self._body_joint_adapter)
        if state is None:
            return VRInputState(timestamp=now, connected=False)
        return state

    def reset(self) -> None:
        with self._lock:
            self._latest_payload = None
            self._latest_recv_time = 0.0

    # -- receive internals ---------------------------------------------------

    def _run(self) -> None:
        while not self._stop_requested.is_set():
            try:
                conn, addr = self._server_socket.accept()
            except TimeoutError:
                continue
            except OSError:
                break

            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self._connections += 1
            connection = self._connections
            logger.info("VR pose client connected from %s:%d", addr[0], addr[1])
            with self._lock:
                self._client_attached = True

            try:
                self._receive_loop(conn, connection)
            finally:
                with self._lock:
                    self._client_attached = False
                    self._latest_payload = None
                if self.control is not None:
                    # Wake a control writer blocked in sendall before waiting for it.
                    try:
                        conn.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
                    self.control.close_session(connection)
                conn.close()
                logger.info("VR pose connection closed. Waiting for next client...")

    def _receive_loop(self, conn: socket.socket, connection: int) -> None:
        reader = RecordReader(max_payload_bytes=UPLINK_MAX_PAYLOAD_BYTES)
        greeted = False
        control_open = False
        while not self._stop_requested.is_set():
            readable, _, _ = select.select([conn], [], [], _ACCEPT_POLL_SEC)
            if not readable:
                continue
            try:
                chunk = conn.recv(_RECV_CHUNK_BYTES)
            except OSError:
                logger.info("VR pose connection lost.")
                return
            if not chunk:
                logger.info("VR pose client closed the connection.")
                return

            payloads = reader.feed(chunk)
            if not greeted and reader.legacy_magic is not None:
                self._reject(
                    f"the headset sends protocol 2 records ({reader.legacy_magic}); "
                    f"this side needs protocol {PROTOCOL_MAJOR} (update the headset app)"
                )
                return
            newest: bytes | None = None
            for payload in payloads:
                kind = self._payload_kind(payload)
                if not greeted:
                    reason, hello = self._check_hello(payload, kind)
                    if reason is not None:
                        self._reject(reason)
                        return
                    greeted = True
                    control_open = self._open_control(conn, connection, hello)
                    continue
                if kind is UplinkKind.OPERATOR_STATE:
                    newest = payload
                elif kind is UplinkKind.CONTROL_REQUEST:
                    self._read_control_request(payload, connection, control_open)
            if newest is not None:
                with self._lock:
                    self._latest_payload = newest
                    self._latest_recv_time = time.monotonic()

    @staticmethod
    def _payload_kind(payload: bytes) -> UplinkKind | None:
        """Body kind of one packet payload; None when it does not parse."""

        try:
            return parse_uplink(payload).kind
        except FramingError:
            return None

    @staticmethod
    def _check_hello(payload: bytes, kind: UplinkKind | None) -> tuple[str | None, HelloInfo | None]:
        """``(None, hello)`` when ``payload`` is a Hello of this protocol version, else ``(reason to close, None)``."""

        if kind is not UplinkKind.HELLO:
            return f"the first record is {'unparsable' if kind is None else kind.name}, not a Hello", None
        try:
            hello = decode_uplink_hello(parse_uplink(payload)).check()
        except FramingError as error:
            return str(error), None
        logger.info(
            "Headset protocol %d.%d (%s)", hello.protocol_major, hello.protocol_minor, hello.sender or "no sender"
        )
        return None, hello

    def _open_control(self, conn: socket.socket, connection: int, hello: HelloInfo) -> bool:
        """Open the control plane on this connection when there is one and the headset says 3.2 or newer."""

        if self.control is None:
            return False
        if hello.protocol_minor < CONTROL_MIN_MINOR:
            logger.info(
                "Control plane off on this connection: the headset speaks %d.%d (needs %d.%d)",
                hello.protocol_major,
                hello.protocol_minor,
                PROTOCOL_MAJOR,
                CONTROL_MIN_MINOR,
            )
            return False
        self.control.open_session(conn, connection)
        logger.info("Control plane on (connection %d)", connection)
        return True

    def _read_control_request(self, payload: bytes, connection: int, control_open: bool) -> None:
        if not control_open:
            logger.warning("Ignoring a ControlRequest: the control plane is not open on this connection")
            return
        try:
            request = decode_control_request(parse_uplink(payload))
        except Exception:  # unverifiable buffer or request_id 0: nothing to answer
            logger.warning("Dropping an undecodable ControlRequest record.", exc_info=True)
            return
        self.control.push_request(connection, request)

    def _reject(self, reason: str) -> None:
        """Log why the connection is closed; a headset retrying in a loop is not logged every time."""

        self.rejected_connections += 1
        now = time.monotonic()
        last_reason, last_time = self._last_reject
        if reason != last_reason or (now - last_time) >= _REJECT_LOG_INTERVAL_SEC:
            self._last_reject = (reason, now)
            logger.error("Closing the VR pose connection: %s", reason)
