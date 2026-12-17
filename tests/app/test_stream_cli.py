"""Stream process (``igris_c_teleop.app.stream``): argument parsing and config overrides."""

import pytest

from igris_c_teleop.app.stream import apply_overrides, parse_args
from igris_c_teleop.app.stream_config import load_pump_config
from igris_c_teleop.downlink import config

pytest.importorskip("yaml")


def test_target_defaults_to_robot_and_rejects_removed_targets():
    assert parse_args([]).target == "robot"
    assert parse_args(["--target", "mujoco"]).target == "mujoco"
    for removed in ("usb", "shm"):
        with pytest.raises(SystemExit):
            parse_args(["--target", removed])
    with pytest.raises(SystemExit):
        parse_args(["--source", "dds"])  # the frame source is always DDS; the option is gone


def test_head_rgb_flag_overrides_the_config_and_defaults_to_the_file():
    base = load_pump_config(config.default_config_path(), "isaac")
    assert base.head_rgb.mode == "request"
    assert apply_overrides(base, parse_args(["--target", "isaac"])).head_rgb.mode == "request"
    on = apply_overrides(base, parse_args(["--target", "isaac", "--head-rgb", "on"])).head_rgb
    assert on.mode == "on" and on.enable and not on.on_request
    off = apply_overrides(base, parse_args(["--target", "isaac", "--head-rgb", "off"])).head_rgb
    assert off.mode == "off" and not off.enable
    assert apply_overrides(base, parse_args(["--target", "isaac", "--head-rgb", "request"])).head_rgb.on_request
    with pytest.raises(SystemExit):
        parse_args(["--target", "isaac", "--head-rgb", "yes"])


def test_beacon_overrides():
    base = load_pump_config(config.default_config_path(), "robot")
    assert apply_overrides(base, parse_args([])).beacon.enable
    cfg = apply_overrides(base, parse_args(["--no-beacon", "--uplink-port", "9202"]))
    assert not cfg.beacon.enable and cfg.beacon.uplink_port == 9202


def test_other_overrides_still_apply():
    cfg = load_pump_config(config.default_config_path(), "robot")
    args = parse_args(["--port", "9200", "--dds-namespace", "igris_c_test", "--dds-domain", "7", "--encoder", "nvenc"])
    cfg = apply_overrides(cfg, args)
    assert cfg.stream.port == 9200 and cfg.dds.namespace == "igris_c_test" and cfg.dds.domain_id == 7
    assert cfg.encoder.codec == "nvenc"
