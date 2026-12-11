"""VR input data model and device interface for the headset uplink.

The decoded form of one ``robros.vr.uplink.OperatorState`` record (vr_link
protocol 3); the wire names differ in places (``Control.resume_id`` is
``resume_count`` here, ``Packet.time_ns`` is ``source_timestamp_ns``). The interface is
device-agnostic so fake and real VR implementations can be exchanged without
changing the consumer.
"""

from __future__ import annotations

import enum
from abc import ABC, abstractmethod
from dataclasses import dataclass

# Wire order of ``Tracking.body_joints``: the PICO body-tracking 24-joint
# skeleton (SMPL-X body order). The retargeting IK config
# (retarget/gmr/ik_configs/vr_to_igris_c.json) names its human bodies with these.
BODY_JOINT_NAMES = (
    "Pelvis",
    "Left_Hip",
    "Right_Hip",
    "Spine1",
    "Left_Knee",
    "Right_Knee",
    "Spine2",
    "Left_Ankle",
    "Right_Ankle",
    "Spine3",
    "Left_Foot",
    "Right_Foot",
    "Neck",
    "Left_Collar",
    "Right_Collar",
    "Head",
    "Left_Shoulder",
    "Right_Shoulder",
    "Left_Elbow",
    "Right_Elbow",
    "Left_Wrist",
    "Right_Wrist",
    "Left_Hand",
    "Right_Hand",
)


@dataclass(frozen=True)
class TrackedPose:
    position_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    quat_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    valid: bool = False


# OpenXR XR_EXT_hand_tracking joint count and order (Palm, Wrist, thumb x4,
# then Metacarpal/Proximal/Intermediate/Distal/Tip for index..little).
HAND_KEYPOINT_COUNT = 26


@dataclass(frozen=True)
class HandTrackingState:
    """One hand-tracking sample for a single hand.

    ``keypoints`` are wrist-relative poses expressed in the wrist frame (26
    entries in OpenXR order, entry 1 is identity). When ``tracked`` is False
    the keypoints are stale and must not be acted on (hand-tracking runtimes
    keep serving last-known poses after tracking loss).
    """

    tracked: bool = False
    # Hand-tracking wrist in the sim world frame. Differs from the
    # body-tracking wrist in body_joints by a per-hand yaw convention offset.
    wrist: TrackedPose = TrackedPose()
    keypoints: tuple[TrackedPose, ...] = ()


class TeleopState(enum.IntEnum):
    """Headset teleop control state (``Control.teleop_state``, wire values).

    Mirrors vr_system ``ETeleopControlState`` plus ``UNKNOWN`` (0), the value
    senders older than the field produce. State, not an event: receivers
    detect transitions themselves (e.g. ``RESUMING`` starts the robot-side
    convergence ramp in igris_c_teleop).
    """

    UNKNOWN = 0
    STOPPED = 1
    COUNTDOWN = 2
    RESUMING = 3
    ACTIVE = 4
    PAUSED = 5

    @classmethod
    def from_wire(cls, value: int) -> "TeleopState":
        try:
            return cls(int(value))
        except ValueError:
            return cls.UNKNOWN


@dataclass(frozen=True)
class ControllerInput:
    trigger: float = 0.0
    grip: float = 0.0
    button_first: float = 0.0  # right: A, left: X
    button_second: float = 0.0  # right: B, left: Y
    button_thumbstick: float = 0.0
    thumbstick: tuple[float, float] = (0.0, 0.0)  # (x, y), each in [-1, 1]
    # The XR runtime tracks this controller (it is in the operator's hand), 2.1.
    # False from senders without the field; then only input activity tells.
    tracked: bool = False


@dataclass(frozen=True)
class PreviewTracking:
    """Live measurement for the retarget preview (wire ``OperatorState.preview``, vr_link 3.1).

    Same conventions as the main skeleton and head. Display only: it must
    never reach the robot's reference path.
    """

    body_joints: tuple[TrackedPose, ...]  # 24 entries in BODY_JOINT_NAMES order
    head: TrackedPose = TrackedPose()


@dataclass(frozen=True)
class VRInputState:
    """Single snapshot of VR tracking input.

    Poses are expressed in the device's world frame using the same axis
    convention as the simulation world (x forward, y left, z up).
    """

    # Monotonic sample time in seconds.
    timestamp: float = 0.0

    head: TrackedPose = TrackedPose()

    left_input: ControllerInput = ControllerInput()
    right_input: ControllerInput = ControllerInput()

    # Device-fused full-body skeleton in BODY_JOINT_NAMES order (24 entries
    # when present, empty tuple when the device provides no skeleton).
    body_joints: tuple[TrackedPose, ...] = ()

    # Whether the device currently delivers valid tracking data.
    connected: bool = True

    episode_started: bool = False
    episode_ended: bool = False

    # Headset-UI recording toggle requests as a monotonic counter (wire
    # Control.record_toggle_count). State, not an event: consumers apply
    # (new - last_seen) % 2 toggles and re-seed last_seen on reconnect.
    record_toggle_count: int = 0

    # Hand-tracking samples. None when the sender build/device provides no
    # hand tracking (schema table absent); present with tracked=False when the
    # hand is merely not tracked this frame.
    left_hand: HandTrackingState | None = None
    right_hand: HandTrackingState | None = None

    # Headset teleop control state at the time of the record (wire
    # Control.teleop_state). UNKNOWN from senders older than the field; always live,
    # even on the frozen snapshots re-sent while Paused/Countdown.
    teleop_state: TeleopState = TeleopState.UNKNOWN

    # Id of the headset's current Start/Resume request (wire Control.resume_id):
    # changes each time the headset enters Resuming. The producer echoes the id
    # whose convergence finished (downlink TeleopFeedback.converged_resume_id).
    # 0 = none.
    resume_count: int = 0

    # Sender clock of this record in ns (wire Packet.time_ns). It runs on the
    # sender's own clock, unrelated to ``timestamp``: use differences only.
    # Each record carries a new value, also the frozen snapshots re-sent while
    # Paused. 0 = the source provides none.
    source_timestamp_ns: int = 0

    # Preview input (3.1); None when the headset shows no preview. A record may carry only this
    # (``body_joints`` empty: the headset is Stopped and has nothing for the robot).
    preview: PreviewTracking | None = None


class VRDevice(ABC):
    """Abstract VR input source polled once per control step."""

    @abstractmethod
    def advance(self, dt: float) -> VRInputState:
        """Advance the device clock by ``dt`` seconds and return the latest state."""
        raise NotImplementedError

    def reset(self) -> None:
        """Reset internal state; the default implementation does nothing."""

    def close(self) -> None:
        """Release device resources; the default implementation does nothing."""
