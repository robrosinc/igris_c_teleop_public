"""The stream process's configuration: the downlink sections plus the robot's.

``downlink.config`` reads the file, applies the target and resolves every section
but two, which name the robot's software: ``dds`` (the robot's DDS domain, topic
naming, state topics and camera topic) and ``robot_state.reference_topic``
(which robot topic feeds the reference group). Those are read here, and
:class:`PumpConfig` carries both parts.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Optional

from ..downlink.config import (
    ConfigError,
    DownlinkConfig,
    PathLike,
    apply_target,
    build_downlink_config,
    load_config_file,
    resolve_data_path,
)
from ..robot.dds.channel import TOPIC_NAMINGS
from ..robot.dds.subscribers import REFERENCE_TOPICS, DdsStateTopics, state_subscription_keys


@dataclass
class DdsConfig:
    """One CycloneDDS participant for the camera topic and the robot-state topics."""

    domain_id: int = 0
    namespace: str = ""
    topic_naming: str = "native"
    config_uri: str = ""
    camera_topic: str = "sensor/eyes_stereo/compressed"
    frame_id: Optional[str] = None
    topics: DdsStateTopics = field(default_factory=DdsStateTopics)
    buffer_capacity: int = 512


@dataclass
class PumpConfig(DownlinkConfig):
    """One target's stream configuration: :class:`DownlinkConfig` and the robot's sections."""

    dds: DdsConfig = field(default_factory=DdsConfig)
    # Which dds.topics entry feeds the reference group when robot_state.reference == "dds":
    # refstate (producer's retargeted MasterArmState_) or lowcmd (inference node's LowCmd_).
    reference_topic: str = "refstate"

    def dds_subscriptions(self) -> set[str]:
        """Subscription keys for ``robot.dds.subscribers.start_state_subscriptions``."""

        return state_subscription_keys(self.robot_state.dds_fields(), self.reference_topic)


def build_pump_config(data: Mapping[str, Any], target: str = "", *, config_path: Optional[Path] = None) -> PumpConfig:
    """Resolve a parsed YAML mapping into :class:`PumpConfig` (raises ConfigError).

    ``target`` selects the ``targets.<target>`` overrides; it is ignored for a
    mapping without ``targets``.
    """

    downlink = build_downlink_config(data, target, config_path=config_path)
    data = apply_target(data, str(target))
    base_dir = Path(config_path).resolve().parent if config_path else None
    dds = dict(data.get("dds") or {})
    robot = dict(data.get("robot_state") or {})

    config_uri = dds.get("config_uri") or dds.get("config") or ""
    if config_uri and not str(config_uri).startswith("file://"):
        config_uri = f"file://{resolve_data_path(config_uri, base_dir=base_dir).resolve()}"
    topics_raw = dict(dds.get("topics") or {})
    topic_naming = str(dds.get("topic_naming", "native"))
    if topic_naming not in TOPIC_NAMINGS:
        raise ConfigError(f"dds.topic_naming must be native or ros_compatible, got {topic_naming!r}")
    dds_cfg = DdsConfig(
        domain_id=int(dds.get("domain_id", 0)),
        namespace=str(dds.get("namespace") or ""),
        topic_naming=topic_naming,
        config_uri=str(config_uri),
        camera_topic=str(dds.get("camera_topic") or dds.get("topic") or DdsConfig.camera_topic),
        frame_id=(dds.get("frame_id") or None),
        topics=DdsStateTopics(
            lowstate=str(topics_raw.get("lowstate", "lowstate")),
            handstate=str(topics_raw.get("handstate", "handstate")),
            handcmd=str(topics_raw.get("handcmd", "handcmd")),
            refstate=str(topics_raw.get("refstate", "gmr/refstate")),
            lowcmd=str(topics_raw.get("lowcmd", DdsStateTopics.lowcmd)),
            recording_state=str(topics_raw.get("recording_state", DdsStateTopics.recording_state)),
            motion_feedback=str(topics_raw.get("motion_feedback", DdsStateTopics.motion_feedback)),
            retarget_preview=str(topics_raw.get("retarget_preview", DdsStateTopics.retarget_preview)),
        ),
        buffer_capacity=int(dds.get("buffer_capacity", 512)),
    )

    reference_topic = str(robot.get("reference_topic", PumpConfig.reference_topic))
    if reference_topic not in REFERENCE_TOPICS:
        raise ConfigError(
            f"robot_state.reference_topic: unknown topic {reference_topic!r} (expected one of {REFERENCE_TOPICS})"
        )

    # dds.namespace may stay empty in the file (the CLI's --dds-namespace fills it); the
    # DDS channel itself refuses an empty namespace at start-up.
    return PumpConfig(
        **{item.name: getattr(downlink, item.name) for item in fields(DownlinkConfig)},
        dds=dds_cfg,
        reference_topic=reference_topic,
    )


def load_pump_config(path: PathLike, target: str = "") -> PumpConfig:
    return build_pump_config(load_config_file(path), target, config_path=Path(path))


__all__ = ["DdsConfig", "PumpConfig", "build_pump_config", "load_pump_config"]
