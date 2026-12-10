"""PC side of the headset link: VRS1 pose uplink and VRL2 downlink (video, calibration, robot state).

``.types`` holds the decoded uplink data model and the ``VRDevice``
interface; ``.network.tcp_device`` (also importable as ``.tcp_device``) holds
the VRS1 framing, the record builder/decoder and the TCP server-side receiver.
The flatc binding is the flat module ``vr_link_generated`` of the
``thirdparty/vr_link`` submodule (the wire schema). Body-joint orientation
conventions are the consumer's concern: pass a ``body_joint_adapter`` (see
``tcp_device``).

The downlink side (``messages``, ``network.tcp_server``, ``video``,
``sources``, ``pipeline``, ``network.dds``) and the stereo calibration
package (``calibration``) are imported explicitly by their users; importing
this package stays dependency-light (flatbuffers + numpy). ``app/stream.py``
is the process that runs the downlink.
"""

from .network.tcp_device import (
    BODY_JOINT_COUNT,
    HEAD_VALID_BIT,
    VRS1_HEADER_FORMAT,
    VRS1_HEADER_SIZE,
    VRS1_MAGIC,
    VRS1_MAX_PAYLOAD_BYTES,
    BodyJointAdapter,
    Quat,
    TcpVRDevice,
    build_vr_state_record,
    decode_vr_state_payload,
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
    "VRS1_HEADER_FORMAT",
    "VRS1_HEADER_SIZE",
    "VRS1_MAGIC",
    "VRS1_MAX_PAYLOAD_BYTES",
    "build_vr_state_record",
    "decode_vr_state_payload",
]
