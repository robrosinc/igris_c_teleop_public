"""Per-message builders/decoders: State (robot part), Calibration, VideoFrame."""

import numpy as np
import pytest

from igris_c_teleop.link.calibration import ideal, schema
from igris_c_teleop.link.messages import (
    BODY_JOINT_COUNT,
    BODY_SERIAL_JOINT_NAMES,
    HAND_MOTOR_COUNT,
    HAND_MOTOR_IDS,
    DownlinkKind,
    RobotStateSample,
    SignalsSample,
    SourceKind,
    build_calibration_payload,
    build_state_payload,
    build_video_frame_payload,
    decode_calibration,
    decode_state,
    decode_video_frame,
    parse_downlink,
    VideoStream,
)
from igris_c_teleop.link.messages.robot_state import vector


def build_robot_state_payload(sample, *, seq, wall_ns, sim_ns=0):
    return build_state_payload(sample, None, seq=seq, wall_ns=wall_ns, sim_ns=sim_ns)


def decode_robot_state(packet):
    robot_state, signals = decode_state(packet)
    assert signals is None  # built without signals
    return robot_state


def test_joint_order_contract_constants():
    assert BODY_JOINT_COUNT == 31 and len(BODY_SERIAL_JOINT_NAMES) == 31
    assert BODY_SERIAL_JOINT_NAMES[:3] == ("waist_yaw", "waist_roll", "waist_pitch")
    assert BODY_SERIAL_JOINT_NAMES[15] == "l_shoulder_pitch" and BODY_SERIAL_JOINT_NAMES[22] == "r_shoulder_pitch"
    assert BODY_SERIAL_JOINT_NAMES[29:] == ("neck_yaw", "neck_pitch")
    assert HAND_MOTOR_COUNT == 12 and HAND_MOTOR_IDS == (11, 12, 13, 14, 15, 16, 21, 22, 23, 24, 25, 26)


def test_robot_state_round_trip_with_all_groups():
    sample = RobotStateSample(
        body_actual=vector(np.arange(31) * 0.01, 100),
        body_reference=vector(np.arange(31) * 0.02, 101),
        hand_actual=vector(np.linspace(0, 1, 12), 102),
        hand_command=vector(np.linspace(1, 0, 12), 103),
        base_pose=(1.0, 2.0, 3.0, 1.0, 0.0, 0.0, 0.0),
    )
    env = parse_downlink(build_robot_state_payload(sample, seq=3, wall_ns=10, sim_ns=20))
    assert env.kind is DownlinkKind.STATE
    out = decode_robot_state(env)
    for name in ("body_actual", "body_reference", "hand_actual", "hand_command"):
        got, want = getattr(out, name), getattr(sample, name)
        assert got.stamp_ns == want.stamp_ns
        assert got.values.dtype == np.float32
        np.testing.assert_allclose(got.values, want.values, rtol=1e-6)
    assert out.base_pose == pytest.approx(sample.base_pose)


def test_robot_state_missing_groups_decode_as_none():
    sample = RobotStateSample(body_actual=vector(np.zeros(31), 5))
    out = decode_robot_state(parse_downlink(build_robot_state_payload(sample, seq=0, wall_ns=0)))
    assert out.body_actual is not None and out.body_actual.stamp_ns == 5
    assert out.body_reference is None and out.hand_actual is None and out.hand_command is None and out.base_pose is None
    assert RobotStateSample().is_empty() and not sample.is_empty()


def test_state_carries_robot_state_and_signals_together_and_leaves_absent_parts_out():
    robot = RobotStateSample(hand_command=vector(np.linspace(0, 1, 12), 9))
    signals = SignalsSample(recording=True, source=SourceKind.ISAAC, arm_hold_right=True, converged_resume_count=4)
    packet = parse_downlink(build_state_payload(robot, signals, seq=5, wall_ns=6, sim_ns=7))
    assert (packet.kind, packet.seq, packet.wall_ns, packet.sim_ns) == (DownlinkKind.STATE, 5, 6, 7)
    out_robot, out_signals = decode_state(packet)
    assert out_signals == signals
    assert out_robot.hand_command.stamp_ns == 9 and out_robot.body_actual is None
    np.testing.assert_allclose(out_robot.hand_command.values, robot.hand_command.values, rtol=1e-6)
    assert decode_state(parse_downlink(build_state_payload(None, signals, seq=0, wall_ns=0))) == (None, signals)
    assert decode_state(parse_downlink(build_state_payload(None, None, seq=0, wall_ns=0))) == (None, None)


def test_robot_state_rejects_wrong_lengths_and_bad_pose():
    with pytest.raises(ValueError):
        build_robot_state_payload(RobotStateSample(body_actual=vector(np.zeros(30))), seq=0, wall_ns=0)
    with pytest.raises(ValueError):
        build_robot_state_payload(RobotStateSample(hand_command=vector(np.zeros(13))), seq=0, wall_ns=0)
    with pytest.raises(ValueError):
        build_robot_state_payload(RobotStateSample(base_pose=(1.0, 2.0)), seq=0, wall_ns=0)
    with pytest.raises(ValueError):
        build_robot_state_payload(RobotStateSample(body_actual=vector([float("nan")] * 31)), seq=0, wall_ns=0)


def test_calibration_round_trip_matches_validated_mapping():
    cal = ideal.ideal_stereo_from_fovy(640, 480, 90.0, 14.0, 52.152)
    env = parse_downlink(build_calibration_payload(cal, seq=1, wall_ns=2))
    assert env.kind is DownlinkKind.CALIBRATION
    out = decode_calibration(env)
    want = schema.strip_meta(schema.validate_calibration(cal))
    assert (out["image_width"], out["image_height"]) == (640, 480)
    assert ideal.flatten_sides(out) == pytest.approx(ideal.flatten_sides(want), rel=1e-6)
    assert len(out["left"]["r"]) == 9


def test_calibration_builder_validates_input():
    with pytest.raises(schema.CalibrationError):
        build_calibration_payload({"image_width": 640}, seq=0, wall_ns=0)


def test_video_frame_round_trip():
    au = bytes(range(256)) * 4
    env = parse_downlink(
        build_video_frame_payload(au, is_key=True, width=1280, height=480, seq=11, wall_ns=7, sim_ns=8)
    )
    assert env.kind is DownlinkKind.VIDEO_FRAME and (env.seq, env.wall_ns, env.sim_ns) == (11, 7, 8)
    frame = decode_video_frame(env)
    assert (frame.width, frame.height, frame.is_key) == (1280, 480, True)
    assert frame.data == au
    with pytest.raises(ValueError):
        build_video_frame_payload(b"", is_key=False, width=1, height=1, seq=0, wall_ns=0)
    assert frame.stream_id is VideoStream.EYES_STEREO  # the default stream


def test_video_frame_stream_id_round_trips_and_rejects_unknown_streams():
    env = parse_downlink(
        build_video_frame_payload(
            b"au", is_key=False, width=640, height=480, seq=1, wall_ns=2, stream_id=VideoStream.HEAD_RGB
        )
    )
    frame = decode_video_frame(env)
    assert (
        frame.stream_id is VideoStream.HEAD_RGB and frame.stream_id == 1 and (frame.width, frame.height) == (640, 480)
    )
    assert (
        decode_video_frame(
            parse_downlink(
                build_video_frame_payload(b"au", is_key=True, width=1, height=1, seq=0, wall_ns=0, stream_id=0)
            )
        ).stream_id
        is VideoStream.EYES_STEREO
    )
    with pytest.raises(ValueError):
        build_video_frame_payload(b"au", is_key=True, width=1, height=1, seq=0, wall_ns=0, stream_id=7)
