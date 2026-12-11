"""Config loading: the packaged stream.yaml per target, target merging, path resolution and validation."""

import pytest

from igris_c_teleop.link.messages import SourceKind
from igris_c_teleop.link.pipeline import config

pytest.importorskip("yaml")

TARGETS = ("robot", "mujoco", "isaac")


def _packaged(target):
    return config.load_pump_config(config.default_config_path(), target)


def test_packaged_config_lists_the_targets():
    path = config.default_config_path()
    assert path.name == "stream.yaml" and path.exists(), path
    assert config.target_names(config.load_config_file(path)) == TARGETS


@pytest.mark.parametrize("target", TARGETS)
def test_packaged_targets_share_the_common_sections(target):
    cfg = _packaged(target)
    assert cfg.target == target
    assert cfg.stream.port == 9100 and cfg.calibration.port == 9101 and cfg.encoder.codec == "libx264"
    assert (cfg.stream.width, cfg.stream.height, cfg.stream.fps) == (1280, 480, 30.0)
    assert (
        cfg.dds.camera_topic == "sensor/eyes_stereo/compressed" and cfg.dds.namespace == "" and cfg.dds.domain_id == 0
    )
    assert cfg.tolerances.actual_ms == 5.0 and cfg.tolerances.reference_ms == 15.0
    # The HUD shows a recorder's state (2026-12-02); without a recorder it stays off.
    assert cfg.signals.recording == "dds" and cfg.dds.topics.recording_state == "recording/state"
    assert cfg.signals.motion_feedback == "dds" and cfg.dds.topics.motion_feedback == "teleop/motion_feedback"
    # Every target shows the inference node's final command as body_reference (2026-10-21); the
    # producer's gmr/refstate stays reachable with reference_topic: refstate.
    assert cfg.robot_state.reference == "dds" and cfg.robot_state.reference_topic == "lowcmd"
    assert cfg.dds.topics.lowcmd == "lowcmd"
    assert cfg.robot_state.dds_fields() == {"actual", "reference", "hand_actual", "hand_command"}
    assert cfg.robot_state.dds_subscriptions() == {"actual", "reference_lowcmd", "hand_actual", "hand_command"}
    head = cfg.head_rgb
    # Subscribed and sent only while the headset asks for it (vr_link 3.1).
    assert head.mode == "request" and head.enable and head.on_request
    assert head.camera_topic == "sensor/d435_color/compressed"
    assert (head.width, head.height, head.fps) == (640, 480, 15.0)
    assert cfg.signals.retarget_preview == "dds" and cfg.dds.topics.retarget_preview == "teleop/retarget_preview"
    beacon = cfg.beacon
    assert beacon.enable and (beacon.port, beacon.period_s, beacon.uplink_port) == (9103, 1.0, 9102)
    assert beacon.name == "" and beacon.interfaces == ()


def test_packaged_robot_target_serves_the_measured_calibration():
    cfg = _packaged("robot")
    assert cfg.calibration.provider == "yaml"
    assert cfg.calibration.yaml_path == config.data_path("calibration/igris_c_eyes_stereo.yaml")
    assert cfg.signals.source is SourceKind.ROBOT


def test_packaged_simulator_targets_serve_the_ideal_model():
    mujoco = _packaged("mujoco")
    assert mujoco.calibration.provider == "ideal_from_config" and mujoco.calibration.yaml_path is None
    assert mujoco.calibration.ideal.model == "pinhole" and mujoco.calibration.ideal.fovy_deg == 90.0
    assert mujoco.signals.source is SourceKind.MUJOCO
    isaac = _packaged("isaac")
    assert isaac.calibration.provider == "ideal_from_config" and isaac.calibration.yaml_path is None
    assert isaac.calibration.ideal.model == "fisheye_equidistant" and isaac.calibration.ideal.focal_px == pytest.approx(
        288.89
    )
    assert isaac.signals.source is SourceKind.ISAAC


def test_target_overrides_merge_key_by_key(tmp_path):
    path = tmp_path / "s.yaml"
    path.write_text(
        "tcp: {port: 9200}\n"
        "calibration: {port: 9300, provider: json}\n"
        "dds: {topics: {lowstate: rt_low, handstate: rt_hand}}\n"
        "targets:\n"
        "  a: {calibration: {provider: ideal_from_config, ideal: {fovy_deg: 80.0}}, dds: {topics: {lowstate: other}}}\n"
        "  b:\n",
        encoding="utf-8",
    )
    a = config.load_pump_config(path, "a")
    assert a.target == "a" and a.stream.port == 9200
    assert (
        a.calibration.port == 9300
        and a.calibration.provider == "ideal_from_config"
        and a.calibration.ideal.fovy_deg == 80.0
    )
    assert a.dds.topics.lowstate == "other" and a.dds.topics.handstate == "rt_hand"  # sibling keys survive
    b = config.load_pump_config(path, "b")  # an empty block overrides nothing
    assert b.calibration.provider == "json" and b.dds.topics.lowstate == "rt_low"
    with pytest.raises(config.ConfigError):
        config.load_pump_config(path, "c")
    with pytest.raises(config.ConfigError):
        config.load_pump_config(path)  # the file has targets, so one must be named


def test_file_without_targets_is_used_for_any_target(tmp_path):
    path = tmp_path / "s.yaml"
    path.write_text("tcp: {port: 9200}\n", encoding="utf-8")
    assert config.load_pump_config(path, "robot").stream.port == 9200
    assert config.load_pump_config(path).stream.port == 9200
    path.write_text("targets: [robot]\n", encoding="utf-8")
    with pytest.raises(config.ConfigError):
        config.load_pump_config(path, "robot")
    path.write_text("targets: {robot: 3}\n", encoding="utf-8")
    with pytest.raises(config.ConfigError):
        config.load_pump_config(path, "robot")


def test_dds_fields_and_topics(tmp_path):
    # The packaged config leaves the namespace empty on purpose; --dds-namespace fills it and
    # DdsChannel.create refuses an empty one.
    path = tmp_path / "s.yaml"
    path.write_text("robot_state: {actual: dds}\ndds: {topics: {lowstate: rt_low}}\n", encoding="utf-8")
    cfg = config.load_pump_config(path)
    assert cfg.dds.namespace == "" and cfg.robot_state.dds_fields() == {"actual"}
    assert cfg.dds.topics.lowstate == "rt_low" and cfg.dds.topics.refstate == "gmr/refstate"


def test_reference_topic_parses_and_names_its_topic(tmp_path):
    path = tmp_path / "s.yaml"
    path.write_text("robot_state: {reference: dds, reference_topic: lowcmd}\n", encoding="utf-8")
    cfg = config.load_pump_config(path)
    assert cfg.robot_state.reference == "dds" and cfg.robot_state.dds_fields() == {"reference"}
    assert cfg.robot_state.dds_subscriptions() == {"reference_lowcmd"} and cfg.dds.topics.lowcmd == "lowcmd"
    path.write_text(
        "robot_state: {reference: dds, reference_topic: lowcmd}\ndds: {topics: {lowcmd: rt/lowcmd}}\n", encoding="utf-8"
    )
    assert config.load_pump_config(path).dds.topics.lowcmd == "rt/lowcmd"
    path.write_text("robot_state: {reference: dds}\n", encoding="utf-8")
    assert config.load_pump_config(path).robot_state.dds_subscriptions() == {"reference"}  # default refstate
    for text in ("robot_state: {reference: lowcmd}\n", "robot_state: {reference: dds, reference_topic: handcmd}\n"):
        path.write_text(text, encoding="utf-8")
        with pytest.raises(config.ConfigError):
            config.load_pump_config(path)


def test_legacy_camera_topic_key(tmp_path):
    path = tmp_path / "s.yaml"
    path.write_text("dds: {topic: cam/raw, namespace: n}\n", encoding="utf-8")
    cfg = config.load_pump_config(path)
    assert cfg.dds.camera_topic == "cam/raw" and cfg.dds.namespace == "n"


def test_relative_paths_resolve_against_the_config_file(tmp_path):
    (tmp_path / "cal.yaml").write_text("x: 1\n", encoding="utf-8")
    path = tmp_path / "stream.yaml"
    path.write_text(
        "calibration: {provider: yaml, yaml: cal.yaml}\ntcp: {encoder: nvenc, bitrate: '4M'}\n", encoding="utf-8"
    )
    cfg = config.load_pump_config(path)
    assert cfg.calibration.yaml_path == tmp_path / "cal.yaml"
    assert cfg.encoder.codec == "h264_nvenc" and cfg.encoder.bitrate == 4_000_000


@pytest.mark.parametrize(
    "text",
    [
        "calibration: {provider: magic}\n",
        "calibration: {provider: ideal_from_source}\n",  # needed the simulator SHM camera metadata (removed)
        "robot_state: {reference: shm}\n",
        "robot_state: {actual: shm}\n",
        "signals: {source: hologram}\n",
        "signals: {recording: tape}\n",
        "signals: {recording: shm}\n",
        "signals: {motion_feedback: pipe}\n",
        "dds: {namespace: n, topic_naming: ros}\n",
        "head_rgb: {resolution: [640]}\n",
    ],
)
def test_invalid_values_are_rejected(tmp_path, text):
    path = tmp_path / "stream.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(config.ConfigError):
        config.load_pump_config(path)


def test_recording_and_motion_feedback_topics(tmp_path):
    path = tmp_path / "stream.yaml"
    path.write_text("signals: {recording: dds, motion_feedback: dds}\n", encoding="utf-8")
    cfg = config.load_pump_config(path)
    assert cfg.signals.recording == "dds" and cfg.signals.motion_feedback == "dds"
    assert (
        cfg.dds.topics.recording_state == "recording/state"
        and cfg.dds.topics.motion_feedback == "teleop/motion_feedback"
    )
    path.write_text("dds: {topics: {recording_state: rec/flag, motion_feedback: teleop/feedback}}\n", encoding="utf-8")
    cfg = config.load_pump_config(path)
    assert cfg.dds.topics.recording_state == "rec/flag" and cfg.dds.topics.motion_feedback == "teleop/feedback"


def test_config_path_precedence(monkeypatch, tmp_path):
    monkeypatch.delenv(config.CONFIG_PATH_ENV, raising=False)
    assert config.resolve_config_path(None) == config.default_config_path()
    monkeypatch.setenv(config.CONFIG_PATH_ENV, str(tmp_path / "env.yaml"))
    assert config.resolve_config_path(None) == tmp_path / "env.yaml"
    assert config.resolve_config_path(tmp_path / "cli.yaml") == tmp_path / "cli.yaml"


def test_path_prefixes_and_data_root(monkeypatch, tmp_path):
    monkeypatch.delenv(config.DATA_DIR_ENV, raising=False)
    assert config.data_root().name == "data" and (config.data_root().parent / "pyproject.toml").is_file()
    assert config.resolve_data_path("pkg:configs/stream.yaml") == config.default_config_path()
    assert config.resolve_data_path("data:calibration/x.yaml") == config.data_root() / "calibration/x.yaml"
    monkeypatch.setenv(config.DATA_DIR_ENV, str(tmp_path / "vrl"))
    assert config.resolve_data_path("data:captures") == tmp_path / "vrl" / "captures"


def test_head_rgb_section_parses(tmp_path):
    path = tmp_path / "s.yaml"
    path.write_text(
        "head_rgb: {enable: true, camera_topic: cam/head, frame_id: d435_color, resolution: [320, 240], fps: 10, bitrate: 1M, gop: 5}\n",
        encoding="utf-8",
    )
    head = config.load_pump_config(path).head_rgb
    assert head.enable and head.camera_topic == "cam/head" and head.frame_id == "d435_color"
    assert (head.width, head.height, head.fps, head.bitrate, head.gop) == (320, 240, 10.0, 1_000_000, 5)
