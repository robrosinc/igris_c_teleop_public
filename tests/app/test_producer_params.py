"""Producer parameters (``igris_c_teleop.app.producer.params``): TeleopParams from the command line."""

import dataclasses

import pytest

from igris_c_teleop.app.producer import parse_args
from igris_c_teleop.app.producer.cli import check_args
from igris_c_teleop.app.producer.params import TeleopParams


def _params(*extra: str) -> TeleopParams:
    return TeleopParams.from_args(parse_args(["--dds_namespace", "igris_c_test", *extra]))


def test_defaults_are_the_command_line_defaults():
    params = _params()
    retarget, walk, converge, arm_hold = params.retarget, params.walk, params.converge, params.arm_hold
    assert (retarget.human_height_m, retarget.neck_yaw_sign, retarget.neck_pitch_sign) == (1.65, 1.0, 1.0)
    assert retarget.finger_source == "auto"
    assert (walk.invert_lateral, walk.invert_yaw, walk.stream_idle) == (False, False, False)
    assert (converge.enabled, converge.in_step, converge.ramp_root) == (True, True, True)
    assert (converge.reconnect_trigger, converge.resume_anchor) == (True, True)
    assert (converge.seconds, converge.max_rate_rad_s, converge.hand_rate) == (1.0, 0.6, 1.0)
    assert (converge.joints, converge.lowstate_max_age_s) == ("upper", 0.5)
    assert (arm_hold.enabled, arm_hold.release_stable_s, arm_hold.release_rate_rad_s) == (True, 0.2, 0.5)


def test_flags_map_to_their_parameters():
    params = _params(
        "--actual_human_height", "1.8", "--invert_neck_yaw", "--invert_neck_pitch", "--finger_source", "grip",
        "--walk_max_linear", "0.3", "--walk_max_yaw_rate", "0.4", "--walk_deadzone", "0.2",
        "--walk_invert_lateral", "--walk_invert_yaw", "--walk_stream_idle",
        "--no_converge", "--converge_seconds", "2", "--converge_max_rad_s", "0.3", "--converge_hand_rate", "0.5",
        "--converge_per_joint", "--converge_joints", "all", "--no_converge_root", "--lowstate_max_age", "0.25",
        "--no_reconnect_converge", "--no_resume_anchor",
        "--arm_hold", "off", "--arm_hold_release_s", "0.4", "--arm_hold_release_rad_s", "0.7",
    )  # fmt: skip
    assert params.retarget == dataclasses.replace(
        params.retarget, human_height_m=1.8, neck_yaw_sign=-1.0, neck_pitch_sign=-1.0, finger_source="grip"
    )
    assert dataclasses.astuple(params.walk) == (0.3, 0.4, 0.2, True, True, True)
    assert dataclasses.astuple(params.converge) == (False, 2.0, 0.3, 0.5, False, "all", False, 0.25, False, False)
    assert dataclasses.astuple(params.arm_hold) == (False, 0.4, 0.7)


def test_reference_only_is_not_a_parameter():
    # --reference_only turns outputs off (and with them the LowState the ramp needs); the ramp setting is unchanged.
    assert _params("--reference_only").converge.enabled


def test_parameters_are_frozen():
    params = _params()
    with pytest.raises(dataclasses.FrozenInstanceError):
        params.retarget.human_height_m = 1.7  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        params.walk = params.walk  # type: ignore[misc]


def test_start_up_checks_keep_their_messages():
    with pytest.raises(SystemExit, match="--dds_namespace is required"):
        check_args(parse_args([]))
    with pytest.raises(SystemExit, match="finger source other than 'none'"):
        check_args(parse_args(["--dds_namespace", "igris_c_test", "--finger_source", "none"]))
    with pytest.raises(SystemExit, match="--preview_dds_topic must not be empty"):
        check_args(parse_args(["--dds_namespace", "igris_c_test", "--no_viewer", "--preview_dds_topic", " "]))
    assert not check_args(parse_args(["--dds_namespace", "igris_c_test", "--replay", "x.vrl3"]))  # no preview
    assert check_args(parse_args(["--dds_namespace", "igris_c_test", "--no_viewer"]))


def test_reference_format_follows_the_target():
    assert parse_args(["--target", "isaac"]).retarget_dds_version == 1
    assert parse_args(["--target", "mujoco"]).retarget_dds_version == 2
    assert parse_args(["--target", "isaac", "--retarget_dds_version", "2"]).retarget_dds_version == 2
