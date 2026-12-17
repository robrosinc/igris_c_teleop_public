"""The igris_c SDK's DDS channel: initialize it and resolve namespaced topics.

``ChannelFactory`` is a process-wide singleton: each process (producer, stream, recorder) creates one
:class:`DdsChannel` and releases it after every reader and writer stopped.
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path

from ..sdk import NO_SDK_HINT, import_sdk

logger = logging.getLogger("igris_c_teleop.dds")

BODY_JOINT_COUNT = 31  # MJCF hinge order == igris_c_sdk 31-motor order (robros_igris_c_v2)
TOPIC_NAMINGS = ("native", "ros_compatible")
NO_DDS_HINT = NO_SDK_HINT


def cyclonedds_xml(interface: str) -> str:
    """Inline CycloneDDS XML pinning traffic to ``interface`` (adds ``DontRoute`` on loopback)."""

    iface = interface.strip()
    if not iface:
        return ""
    if any(ch in iface for ch in ('"', "<", ">", "&")) or any(ch.isspace() for ch in iface):
        raise ValueError(f"invalid CycloneDDS interface name {interface!r}")
    dont_route = "<DontRoute>true</DontRoute>" if iface == "lo" else ""
    return (
        "<CycloneDDS><Domain><General>"
        f'<Interfaces><NetworkInterface name="{iface}" autodetermine="false"/></Interfaces>'
        f"{dont_route}"
        "</General></Domain></CycloneDDS>"
    )


def resolve_config_uri(raw: str | None, *, base_dir: Path | None = None) -> str:
    """``""``, a ``file://`` URI, or a path (relative to ``base_dir``) -> CycloneDDS URI."""

    if not raw:
        return ""
    raw = str(raw)
    if raw.startswith("file://"):
        return raw
    path = Path(raw)
    if not path.is_absolute() and base_dir is not None:
        path = Path(base_dir) / path
    return f"file://{os.path.abspath(path)}"


_INTERFACE_NAME = re.compile(r"<NetworkInterface\b[^>]*\bname\s*=\s*[\"']([^\"']+)[\"']")


def pinned_interfaces(config_uri: str = "") -> str:
    """Network interface names the CycloneDDS configuration pins DDS to, comma separated ("" = not pinned).

    Reads ``config_uri`` (or ``$CYCLONEDDS_URI`` when it is empty): inline XML,
    or a ``file://`` URI / path whose file is read. Best effort for the
    headset's link page: anything unreadable gives "".
    """

    text = str(config_uri or os.environ.get("CYCLONEDDS_URI", "")).strip()
    if not text:
        return ""
    if not text.startswith("<"):
        try:
            text = Path(text[len("file://") :] if text.startswith("file://") else text).read_text(errors="replace")
        except OSError:
            return ""
    return ",".join(dict.fromkeys(_INTERFACE_NAME.findall(text)))


class DdsChannel:
    """The SDK's ``ChannelFactory`` singleton: create once per process, ``release`` after every reader and writer."""

    def __init__(self, sdk, channel, *, domain_id: int, namespace: str, topic_naming: str) -> None:
        self.sdk = sdk
        self._channel = channel
        self.domain_id = int(domain_id)
        self.namespace = str(namespace)
        self.topic_naming = topic_naming
        self._released = False

    @classmethod
    def create(
        cls,
        *,
        domain_id: int,
        namespace: str,
        topic_naming: str = "native",
        interface: str = "",
        config_uri: str = "",
        sdk=None,
    ) -> DdsChannel:
        """Initialize the factory on ``domain_id`` / ``namespace`` with ``topic_naming``.

        ``config_uri`` (CycloneDDS XML or URI) wins over ``interface`` (pins DDS to that interface); with
        neither, CycloneDDS honours ``$CYCLONEDDS_URI``. Raises ``ValueError`` for a bad naming, an empty
        namespace or a bad interface name, ``ImportError`` without the SDK and ``RuntimeError`` when the
        factory does not initialize or the binding cannot take the naming.
        """

        if topic_naming not in TOPIC_NAMINGS:
            raise ValueError(f"topic_naming must be one of {TOPIC_NAMINGS}, got {topic_naming!r}.")
        if not namespace:
            raise ValueError("DDS namespace must not be empty: a wrong namespace fails silently on the wire.")
        effective_config = str(config_uri or (cyclonedds_xml(interface) if interface else ""))
        if sdk is None:
            sdk = import_sdk()
        channel = sdk.ChannelFactory.Instance()
        parse_naming = getattr(sdk, "parse_topic_naming", None)
        if parse_naming is not None:
            channel.Init(int(domain_id), str(namespace), effective_config, parse_naming(topic_naming))
        else:
            # Older binding: Init(domain_id, ns[, config]); only native naming exists there.
            if topic_naming != "native":
                raise RuntimeError("This igris_c_sdk binding predates topic naming; only 'native' is available.")
            if effective_config:
                channel.Init(int(domain_id), str(namespace), effective_config)
            else:
                channel.Init(int(domain_id), str(namespace))
        if hasattr(channel, "IsInitialized") and not channel.IsInitialized():
            raise RuntimeError(
                f"igris_c_sdk ChannelFactory failed to initialize (domain {domain_id}, namespace {namespace!r})."
            )
        # The wire contract (type names, service topic prefix) is whatever the installed wheel was
        # built from, so it must match the robot bridge; log what we actually loaded.
        logger.info(
            "igris_c_sdk %s from %s (domain %d, namespace %r, naming %s)",
            getattr(sdk, "__version__", "?"),
            getattr(sdk, "__file__", "?"),
            int(domain_id),
            namespace,
            topic_naming,
        )
        return cls(sdk, channel, domain_id=domain_id, namespace=namespace, topic_naming=topic_naming)

    def resolve(self, topic: str) -> str:
        """Wire name of a bare topic under the configured namespace/naming."""

        resolver = getattr(self._channel, "resolve", None)
        if resolver is not None:
            return str(resolver(topic))
        bare = topic[1:] if topic.startswith("/") else topic
        if self.topic_naming == "ros_compatible":
            return f"rt/{self.namespace}/{bare}"
        return f"{self.namespace}/{bare}"

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        try:
            self._channel.Release()
        except Exception as exc:  # teardown must not mask the run's outcome
            logger.warning("igris_c_sdk ChannelFactory release failed: %s", exc)


__all__ = [
    "BODY_JOINT_COUNT",
    "NO_DDS_HINT",
    "TOPIC_NAMINGS",
    "DdsChannel",
    "cyclonedds_xml",
    "pinned_interfaces",
    "resolve_config_uri",
]
