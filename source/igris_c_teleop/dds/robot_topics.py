"""Read-only robot topics for the recorder: robot state, the commands on the wire, camera streams.

Nothing here commands the robot. The decoders use the accessors of igris_c_sdk 2.1.x and are lenient:
a message is dropped only when its layout cannot be mapped (wrong element count, unusable motor ids);
values are stored as received, NaN included.

Subscriber callbacks run on an SDK thread: they take the receive time first, copy the values out,
never raise and never keep the message.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Generic, Protocol, TypeVar

import numpy as np
from vr_link.network.dds.subscribers import header_stamp_ns
from vr_link.sources.dds_camera import normalize_frame_id, payload_bytes

from ..retarget.hands import HAND_COMMAND_DIM, MOTOR_IDS
from .channel import BODY_JOINT_COUNT, DdsChannel
from .cmd_vel import DEFAULT_CMD_VEL_TOPIC
from .hand_cmd import DEFAULT_HAND_TOPIC
from .state_readers import DEFAULT_LOWSTATE_TOPIC, DEFAULT_ROBOTSTATE_TOPIC

logger = logging.getLogger("igris_c_teleop.dds")

DEFAULT_HANDSTATE_TOPIC = "handstate"
DEFAULT_LOWCMD_TOPIC = "lowcmd"
CAMERA_QUEUE_FRAMES = 16  # frames a camera reader holds between two takes
CLOCK_RESET_NS = 1_000_000_000  # a capture stamp this far behind the last kept one restarts the rate limit

T = TypeVar("T")


class CameraStream(Protocol):
    """What a reader needs to know of a camera stream (``recording.cameras.CameraStream``)."""

    name: str
    topic: str  # bare CompressedImage topic
    cameras: tuple[str, ...]
    info_topics: tuple[str, ...]  # bare CameraInfo topic of each camera


@dataclass(frozen=True)
class Received(Generic[T]):
    value: T
    received_at: float  # time.monotonic() of the callback


@dataclass(frozen=True)
class ImuSample:
    stamp_ns: int  # IMU sample time (its own header)
    quat_wxyz: np.ndarray
    gyro: np.ndarray
    accel: np.ndarray
    orientation_valid: bool  # False when the message carried no unit quaternion (identity is stored then)
    frame_id: str


@dataclass(frozen=True)
class BodyState:
    stamp_ns: int
    q: np.ndarray
    dq: np.ndarray
    tau_est: np.ndarray
    frame_id: str
    imu: ImuSample


@dataclass(frozen=True)
class HandState:
    stamp_ns: int
    value: np.ndarray
    status_bits: np.ndarray | None


@dataclass(frozen=True)
class RobotMode:
    state: int
    environment: int
    stamp_ns: int


@dataclass(frozen=True)
class BodyCommand:
    stamp_ns: int
    q: np.ndarray
    dq: np.ndarray
    tau: np.ndarray
    kp: np.ndarray
    kd: np.ndarray
    valid_mask: np.ndarray  # derived from the wire: False where kp, kd and tau are all zero
    kinematic_modes: np.ndarray


@dataclass(frozen=True)
class HandCommand:
    stamp_ns: int
    value: np.ndarray  # MOTOR_IDS order; NaN for a motor the message did not name


@dataclass(frozen=True)
class BaseVelocity:
    stamp_ns: int
    value: np.ndarray  # vx, vy [m/s], yaw rate [rad/s]


@dataclass(frozen=True)
class CameraFrame:
    stream: str
    stamp_ns: int  # capture time of the sender
    encoding: str
    frame_id: str
    data: bytes  # as received


@dataclass(frozen=True)
class CameraCalibration:
    width: int
    height: int
    K: np.ndarray
    D: np.ndarray
    distortion_model: str
    stamp_ns: int
    frame_id: str


@dataclass(frozen=True)
class RobotSnapshot:
    """Newest sample of every state and command topic; None before the first one."""

    body: Received[BodyState] | None = None
    hand: Received[HandState] | None = None
    mode: Received[RobotMode] | None = None
    command: Received[BodyCommand] | None = None
    hand_command: Received[HandCommand] | None = None
    base: Received[BaseVelocity] | None = None


@dataclass(frozen=True)
class RobotTopicNames:
    lowstate: str = DEFAULT_LOWSTATE_TOPIC
    handstate: str = DEFAULT_HANDSTATE_TOPIC
    robotstate: str = DEFAULT_ROBOTSTATE_TOPIC
    lowcmd: str = DEFAULT_LOWCMD_TOPIC
    handcmd: str = DEFAULT_HAND_TOPIC
    cmd_vel: str = DEFAULT_CMD_VEL_TOPIC


def _frame_id(message: Any) -> str:
    return normalize_frame_id(message.header().frame_id())


def _vector3(vector: Any) -> np.ndarray:
    return np.array([vector.x(), vector.y(), vector.z()], dtype=np.float32)


def decode_lowstate(message: Any) -> BodyState:
    joints = list(message.joint_state())
    if len(joints) != BODY_JOINT_COUNT:
        raise ValueError(f"lowstate joint_state has {len(joints)} entries, expected {BODY_JOINT_COUNT}")
    q = np.fromiter((joint.q() for joint in joints), np.float32, BODY_JOINT_COUNT)
    dq = np.fromiter((joint.dq() for joint in joints), np.float32, BODY_JOINT_COUNT)
    tau = np.fromiter((joint.tau_est() for joint in joints), np.float32, BODY_JOINT_COUNT)
    imu_message = message.imu_state()
    orientation = imu_message.orientation()
    quat = np.array([orientation.w(), orientation.x(), orientation.y(), orientation.z()], dtype=np.float32)
    norm = float(np.linalg.norm(quat)) if np.isfinite(quat).all() else 0.0
    valid = abs(norm - 1.0) < 1e-3
    if norm < 1e-6:
        quat, norm = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), 1.0  # an unset IMU message carries zeros
    imu = ImuSample(
        stamp_ns=header_stamp_ns(imu_message),
        quat_wxyz=quat / norm,
        gyro=_vector3(imu_message.angular_velocity()),
        accel=_vector3(imu_message.linear_acceleration()),
        orientation_valid=valid,
        frame_id=_frame_id(imu_message),
    )
    return BodyState(stamp_ns=header_stamp_ns(message), q=q, dq=dq, tau_est=tau, frame_id=_frame_id(message), imu=imu)


def decode_handstate(message: Any) -> HandState:
    motors = list(message.motor_state())
    if len(motors) != HAND_COMMAND_DIM:
        raise ValueError(f"handstate motor_state has {len(motors)} entries, expected {HAND_COMMAND_DIM}")
    value = np.fromiter((motor.q() for motor in motors), np.float32, HAND_COMMAND_DIM)
    bits = None
    if all(hasattr(motor, "status_bits") for motor in motors):
        bits = np.array([motor.status_bits() for motor in motors], dtype=np.uint32)
    return HandState(stamp_ns=header_stamp_ns(message), value=value, status_bits=bits)


def decode_robotstate(message: Any) -> RobotMode:
    return RobotMode(
        state=int(message.state()), environment=int(message.environment()), stamp_ns=header_stamp_ns(message)
    )


def decode_lowcmd(message: Any) -> BodyCommand:
    motors = list(message.motors())
    if len(motors) != BODY_JOINT_COUNT:
        raise ValueError(f"lowcmd motors has {len(motors)} entries, expected {BODY_JOINT_COUNT}")
    ids = [int(motor.id()) for motor in motors]
    if ids != list(range(BODY_JOINT_COUNT)):
        # The slot is the motor id; a message whose ids are not exactly the 31 slots cannot be mapped.
        if sorted(ids) != list(range(BODY_JOINT_COUNT)):
            raise ValueError(f"lowcmd motor ids are not the {BODY_JOINT_COUNT} slots: {ids}")
        motors = [motors[ids.index(slot)] for slot in range(BODY_JOINT_COUNT)]
    fields = {
        name: np.fromiter((getattr(motor, name)() for motor in motors), np.float32, BODY_JOINT_COUNT)
        for name in ("q", "dq", "tau", "kp", "kd")
    }
    valid = ~((fields["kp"] == 0.0) & (fields["kd"] == 0.0) & (fields["tau"] == 0.0))
    modes = np.array([int(mode) for mode in message.kinematic_modes()], dtype=np.int32)
    return BodyCommand(stamp_ns=header_stamp_ns(message), valid_mask=valid, kinematic_modes=modes, **fields)


def decode_handcmd(message: Any, motor_ids: Sequence[int] = MOTOR_IDS) -> HandCommand:
    slots = {int(motor_id): slot for slot, motor_id in enumerate(motor_ids)}
    value = np.full(len(slots), np.nan, dtype=np.float32)
    for motor in message.motor_cmd():
        slot = slots.get(int(motor.id()))
        if slot is not None:
            value[slot] = float(motor.q())
    return HandCommand(stamp_ns=header_stamp_ns(message), value=value)


def decode_twist(message: Any) -> BaseVelocity:
    twist = message.twist()
    value = np.array([twist.linear().x(), twist.linear().y(), twist.angular().z()], dtype=np.float32)
    return BaseVelocity(stamp_ns=header_stamp_ns(message), value=value)


def decode_camera_info(message: Any) -> CameraCalibration:
    return CameraCalibration(
        width=int(message.width()),
        height=int(message.height()),
        K=np.asarray(message.k(), dtype=np.float64).reshape(3, 3),
        D=np.asarray(message.d(), dtype=np.float64),
        distortion_model=str(message.distortion_model()),
        stamp_ns=header_stamp_ns(message),
        frame_id=_frame_id(message),
    )


def _subscriber(channel: DdsChannel, class_name: str, topic: str, qos: str) -> Any:
    sdk = channel.sdk
    subscriber_class = getattr(sdk, class_name, None)
    if subscriber_class is None:
        raise SystemExit(f"igris_c_sdk has no {class_name} (needed for {topic!r}); binding version mismatch.")
    return subscriber_class(topic, getattr(sdk.QosProfile, qos)())


def _stop(subscriber: Any, topic: str) -> None:
    try:
        stop = getattr(subscriber, "stop", None)
        if stop is not None:
            stop()
    except Exception as exc:  # noqa: BLE001
        logger.warning("igris_c_sdk subscriber stop failed on %s: %s", topic, exc)


class LatestTopicReader(Generic[T]):
    """One SDK subscriber keeping the newest decoded sample with its receive time."""

    def __init__(
        self,
        channel: DdsChannel,
        subscriber_class: str,
        topic: str,
        decode: Callable[[Any], T],
        *,
        qos: str = "SensorData",
    ) -> None:
        self.topic = str(topic)
        self.resolved_topic = channel.resolve(self.topic)
        self._decode = decode
        self._lock = threading.Lock()
        self._latest: Received[T] | None = None
        self.received = 0
        self.errors = 0
        self._subscriber = _subscriber(channel, subscriber_class, self.topic, qos)
        if not self._subscriber.init(self._on_message):
            raise SystemExit(f"igris_c_sdk {subscriber_class} failed to initialize on {self.resolved_topic!r}.")

    def _on_message(self, message: Any) -> None:
        received_at = time.monotonic()
        try:
            value = self._decode(message)
        except Exception as exc:  # noqa: BLE001
            self.errors += 1
            if self.errors in (1, 10, 100) or self.errors % 1000 == 0:
                logger.warning("%s: message dropped (%d so far): %s", self.resolved_topic, self.errors, exc)
            return
        with self._lock:
            self._latest = Received(value, received_at)
            self.received += 1

    def latest(self) -> Received[T] | None:
        with self._lock:
            return self._latest

    def close(self) -> None:
        _stop(self._subscriber, self.resolved_topic)


class CameraStreamReader:
    """Frames of one camera stream as sent, collected only while armed.

    The image payload is read from the message only for a frame that is kept: the binding converts
    it to a Python list on every access. ``take`` hands every kept frame out once, in arrival order.
    """

    def __init__(
        self, channel: DdsChannel, stream: CameraStream, *, max_hz: float = 0.0, max_pending: int = CAMERA_QUEUE_FRAMES
    ) -> None:
        if max_hz < 0.0:
            raise ValueError("max_hz must not be negative")
        self.stream = stream
        self.resolved_topic = channel.resolve(stream.topic)
        self._min_period_ns = int(np.ceil(1e9 / max_hz)) if max_hz > 0.0 else 0
        self._lock = threading.Lock()
        self._pending: deque[Received[CameraFrame]] = deque()
        self._max_pending = max(1, int(max_pending))
        self._armed = False
        self._last_stamp: int | None = None
        self.received = 0
        self.kept = 0
        self.overflowed = 0
        self.invalid_stamps = 0
        self.errors = 0
        self._subscriber = _subscriber(channel, "CompressedImageSubscriber", stream.topic, "SensorData")
        if not self._subscriber.init(self._on_message):
            raise SystemExit(f"igris_c_sdk CompressedImageSubscriber failed to initialize on {self.resolved_topic!r}.")

    def arm(self) -> None:
        """Start collecting; the first frame after this call is always kept."""

        with self._lock:
            self._pending.clear()
            self._last_stamp = None
            self._armed = True

    def disarm(self) -> None:
        with self._lock:
            self._armed = False

    def _on_message(self, message: Any) -> None:
        received_at = time.monotonic()
        self.received += 1
        if not self._armed:
            return
        try:
            stamp = header_stamp_ns(message)
            if stamp <= 0:
                self.invalid_stamps += 1
                if self.invalid_stamps == 1:
                    logger.warning("%s: frames without a capture stamp are not recorded", self.resolved_topic)
                return
            last = self._last_stamp
            if last is not None and last - CLOCK_RESET_NS < stamp < last + max(self._min_period_ns, 1):
                return  # the same frame again, or closer to the last kept one than the rate limit allows
            frame = CameraFrame(
                stream=self.stream.name,
                stamp_ns=stamp,
                encoding=str(message.format()),
                frame_id=_frame_id(message),
                data=payload_bytes(message.data()),
            )
        except Exception as exc:  # noqa: BLE001
            self.errors += 1
            if self.errors in (1, 10, 100) or self.errors % 1000 == 0:
                logger.warning("%s: frame dropped (%d so far): %s", self.resolved_topic, self.errors, exc)
            return
        with self._lock:
            if not self._armed:
                return
            self._last_stamp = stamp
            if len(self._pending) >= self._max_pending:
                self._pending.popleft()
                self.overflowed += 1
            self._pending.append(Received(frame, received_at))
            self.kept += 1

    def take(self) -> list[Received[CameraFrame]]:
        with self._lock:
            frames = list(self._pending)
            self._pending.clear()
        return frames

    def close(self) -> None:
        self.disarm()
        _stop(self._subscriber, self.resolved_topic)


class RobotTopics:
    """Every robot topic a recording reads: state, commands, the selected camera streams."""

    def __init__(
        self, channel: DdsChannel, *, names: RobotTopicNames = RobotTopicNames(), image_max_hz: float = 0.0
    ) -> None:
        self._channel = channel
        self._image_max_hz = float(image_max_hz)
        self.names = names
        self._body = LatestTopicReader(channel, "LowStateSubscriber", names.lowstate, decode_lowstate)
        self._hand = LatestTopicReader(channel, "HandStateSubscriber", names.handstate, decode_handstate)
        self._mode = LatestTopicReader(
            channel, "RobotStateSubscriber", names.robotstate, decode_robotstate, qos="Default"
        )
        self._command = LatestTopicReader(channel, "LowCmdSubscriber", names.lowcmd, decode_lowcmd)
        self._hand_command = LatestTopicReader(channel, "HandCmdSubscriber", names.handcmd, decode_handcmd)
        self._base = LatestTopicReader(channel, "TwistStampedSubscriber", names.cmd_vel, decode_twist, qos="Default")
        self._cameras: dict[str, CameraStreamReader] = {}
        self._camera_info: dict[str, LatestTopicReader[CameraCalibration]] = {}  # by camera name
        self._armed = False
        logger.info(
            "Recorder inputs (read only): %s",
            ", ".join(reader.resolved_topic for reader in self._state_readers()),
        )

    def _state_readers(self) -> tuple[LatestTopicReader, ...]:
        return (self._body, self._hand, self._mode, self._command, self._hand_command, self._base)

    @property
    def cameras(self) -> tuple[str, ...]:
        return tuple(self._cameras)

    def set_cameras(self, streams: Iterable[CameraStream]) -> None:
        """Subscribe exactly these camera streams (and the CameraInfo of their cameras)."""

        wanted = {stream.name: stream for stream in streams}
        for name in [name for name in self._cameras if name not in wanted]:
            stream = self._cameras[name].stream
            self._cameras.pop(name).close()
            for camera in stream.cameras:
                self._camera_info.pop(camera).close()
            logger.info("Camera stream %s no longer subscribed", name)
        for name, stream in wanted.items():
            if name in self._cameras:
                continue
            reader = CameraStreamReader(self._channel, stream, max_hz=self._image_max_hz)
            if self._armed:
                reader.arm()
            self._cameras[name] = reader
            for camera, topic in zip(stream.cameras, stream.info_topics):
                self._camera_info[camera] = LatestTopicReader(
                    self._channel, "CameraInfoSubscriber", topic, decode_camera_info
                )
            logger.info("Camera stream %s subscribed on %s", name, reader.resolved_topic)

    def arm_cameras(self) -> None:
        self._armed = True
        for reader in self._cameras.values():
            reader.arm()

    def disarm_cameras(self) -> None:
        self._armed = False
        for reader in self._cameras.values():
            reader.disarm()

    def snapshot(self) -> RobotSnapshot:
        return RobotSnapshot(
            body=self._body.latest(),
            hand=self._hand.latest(),
            mode=self._mode.latest(),
            command=self._command.latest(),
            hand_command=self._hand_command.latest(),
            base=self._base.latest(),
        )

    def take_frames(self) -> list[Received[CameraFrame]]:
        """Every camera frame kept since the last call, stream by stream in arrival order."""

        frames: list[Received[CameraFrame]] = []
        for reader in self._cameras.values():
            frames.extend(reader.take())
        return frames

    def camera_info(self) -> dict[str, Received[CameraCalibration]]:
        """Newest CameraInfo by camera name, for the cameras that published one."""

        return {
            camera: sample for camera, reader in self._camera_info.items() if (sample := reader.latest()) is not None
        }

    def counters(self) -> dict[str, Any]:
        counts: dict[str, Any] = {
            reader.topic: dict(received=reader.received, errors=reader.errors) for reader in self._state_readers()
        }
        for name, reader in self._cameras.items():
            counts[name] = dict(
                received=reader.received,
                kept=reader.kept,
                overflowed=reader.overflowed,
                invalid_stamps=reader.invalid_stamps,
                errors=reader.errors,
            )
        return counts

    def close(self) -> None:
        for reader in (*self._cameras.values(), *self._camera_info.values(), *self._state_readers()):
            reader.close()
        self._cameras.clear()
        self._camera_info.clear()


__all__ = [
    "DEFAULT_HANDSTATE_TOPIC",
    "DEFAULT_LOWCMD_TOPIC",
    "BaseVelocity",
    "BodyCommand",
    "BodyState",
    "CameraCalibration",
    "CameraFrame",
    "CameraStreamReader",
    "HandCommand",
    "HandState",
    "ImuSample",
    "LatestTopicReader",
    "Received",
    "RobotMode",
    "RobotSnapshot",
    "RobotTopicNames",
    "RobotTopics",
    "decode_camera_info",
    "decode_handcmd",
    "decode_handstate",
    "decode_lowcmd",
    "decode_lowstate",
    "decode_robotstate",
    "decode_twist",
]
