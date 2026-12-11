"""PC side of the headset link (vr_link protocol 3): pose uplink and downlink (video, calibration, state).

``.types`` holds the decoded uplink data model and the ``VRDevice``
interface; ``.network.tcp_device`` holds the ``OperatorState`` record
builder/decoder and the TCP server-side receiver. The flatc bindings are the
flat modules ``vr_link_uplink_generated`` / ``vr_link_downlink_generated`` of
the ``thirdparty/vr_link`` submodule (the wire schema). Body-joint orientation
conventions are the consumer's concern: pass a ``body_joint_adapter`` (see
``network.tcp_device``).

The downlink side (``messages``, ``network.tcp_server``, ``video``,
``sources``, ``pipeline``, ``network.dds``) and the stereo calibration
package (``calibration``) are imported explicitly by their users.
``app/stream.py`` is the process that runs the downlink.
"""

from .network.tcp_device import (
    BODY_JOINT_COUNT,
    HEAD_VALID_BIT,
    BodyJointAdapter,
    Quat,
    TcpVRDevice,
    build_operator_record,
    decode_operator_payload,
)
from .types import (
    BODY_JOINT_NAMES,
    HAND_KEYPOINT_COUNT,
    ControllerInput,
    HandTrackingState,
    TrackedPose,
    VRDevice,
    VRInputState,
)

__all__ = [
    "BODY_JOINT_COUNT",
    "BODY_JOINT_NAMES",
    "BodyJointAdapter",
    "ControllerInput",
    "HAND_KEYPOINT_COUNT",
    "HEAD_VALID_BIT",
    "HandTrackingState",
    "Quat",
    "TcpVRDevice",
    "TrackedPose",
    "VRDevice",
    "VRInputState",
    "build_operator_record",
    "decode_operator_payload",
]
