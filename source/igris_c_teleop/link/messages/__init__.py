"""Wire messages of the headset link (vr_link protocol 3): framed FlatBuffers packets.

Every record on the three TCP connections is ``frame_payload(<Packet bytes>)``.
The modules wrap the generated ``vr_link_downlink_generated`` /
``vr_link_uplink_generated`` accessors so the rest of the package (and tests)
never touch FlatBuffers directly:

* :mod:`.framing`     VRL3 framing, ``RecordReader``, protocol version, ``Hello``
* :mod:`.downlink`    downlink ``Packet`` (PC -> headset), ``parse_downlink``
* :mod:`.uplink`      uplink ``Packet`` (headset -> PC), ``parse_uplink``, ``CalibrationRequest``,
  ``StreamControl`` (3.1)
* :mod:`.video`       ``VideoFrame`` (one H.264 access unit)
* :mod:`.calibration` ``Calibration``, ``CalibrationUnavailable`` (3.1)
* :mod:`.state`       ``State`` = :mod:`.robot_state` (frame-matched joint state) +
  :mod:`.signals` (producer feedback, recording flag, source kind, DDS settings)
* :mod:`.preview`     ``RetargetPreview`` (3.1)
* :mod:`.beacon`      ``Beacon`` (3.1, UDP discovery)
* :mod:`.control`     ``ControlRequest``, ``ControlCatalog``, ``ControlStatus``, ``ControlResult`` (3.2, port 9102)

The uplink ``OperatorState`` body is built and decoded in
:mod:`..network.tcp_device`.
"""

from .framing import (  # noqa: F401
    DOWNLINK_MAX_PAYLOAD_BYTES,
    HEADER_FORMAT,
    HEADER_SIZE,
    PROTOCOL_MAJOR,
    PROTOCOL_MINOR,
    UPLINK_MAX_PAYLOAD_BYTES,
    VRL3_MAGIC,
    FramingError,
    HelloInfo,
    ProtocolMismatch,
    RecordReader,
    frame_payload,
)
from .downlink import (  # noqa: F401
    DownlinkKind,
    DownlinkPacket,
    build_hello_payload,
    decode_hello,
    parse_downlink,
)
from .uplink import (  # noqa: F401
    StreamRequest,
    UplinkKind,
    UplinkPacket,
    build_calibration_request_payload,
    build_stream_control_payload,
    build_uplink_hello_payload,
    decode_stream_control,
    decode_uplink_hello,
    parse_uplink,
)
from .beacon import DEFAULT_BEACON_PORT, BeaconInfo, build_beacon_payload, decode_beacon  # noqa: F401
from .calibration import (  # noqa: F401
    CalibrationUnavailableReason,
    build_calibration_payload,
    build_calibration_unavailable_payload,
    decode_calibration,
    decode_calibration_unavailable,
)
from .control import (  # noqa: F401
    ControlHud,
    ControlItem,
    ControlItemState,
    ControlKind,
    ControlOutcome,
    ControlPage,
    ControlRequestInfo,
    ControlResultInfo,
    ControlTone,
    build_control_catalog_payload,
    build_control_request_payload,
    build_control_result_payload,
    build_control_status_payload,
    decode_control_catalog,
    decode_control_request,
    decode_control_result,
    decode_control_status,
)
from .preview import build_retarget_preview_payload  # noqa: F401
from .robot_state import (  # noqa: F401
    BODY_JOINT_COUNT,
    BODY_SERIAL_JOINT_NAMES,
    HAND_MOTOR_COUNT,
    HAND_MOTOR_IDS,
    RobotStateSample,
    StampedVector,
)
from .signals import SignalsSample, SourceKind  # noqa: F401
from .state import build_state_payload, decode_state  # noqa: F401
from .teleop_dds import (  # noqa: F401  (DDS Joy_ layout, not a packet body)
    CONTROLLER_TOPIC,
    MOTION_FEEDBACK_TOPIC,
    RECORDING_STATE_TOPIC,
    RETARGET_PREVIEW_TOPIC,
    ControllerSample,
    MotionFeedbackSample,
    RecordingStateSample,
    RecordToggleTracker,
    RetargetPreviewSample,
    controller_sample_from_vr_state,
    decode_controller,
    decode_motion_feedback,
    decode_recording_state,
    encode_controller,
    encode_motion_feedback,
    encode_recording_state,
    encode_retarget_preview,
)
from .video import VideoFrameMsg, VideoStream, build_video_frame_payload, decode_video_frame  # noqa: F401
