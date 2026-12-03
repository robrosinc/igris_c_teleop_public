"""HWC absolute pelvis-height commands over SDK DDS."""

from __future__ import annotations

import logging

from vr_link.utils.clocks import split_ns

from .channel import DdsChannel, sdk_type

logger = logging.getLogger("igris_c_teleop.dds")

DEFAULT_PELVIS_HEIGHT_TOPIC = "pelvis_height"
PELVIS_HEIGHT_TAG = "igris_c.pelvis_height.v1"


class PelvisHeightDdsPublisher:
    """Publish absolute pelvis height targets in meters."""

    def __init__(self, channel: DdsChannel, topic: str = DEFAULT_PELVIS_HEIGHT_TOPIC) -> None:
        sdk = channel.sdk
        self._joy_type = sdk_type(sdk, "Joy")
        self._header_type = sdk_type(sdk, "Header")
        self._time_type = sdk_type(sdk, "Time")
        self.topic = str(topic)
        self.resolved_topic = channel.resolve(self.topic)
        qos = sdk.QosProfile.Default()
        qos.depth = 1
        self._publisher = sdk.JoyPublisher(self.topic, qos)
        if not self._publisher.init():
            raise SystemExit(f"igris_c_sdk JoyPublisher failed to initialize on {self.topic!r}.")

    def publish(self, height: float, stamp_ns: int) -> None:
        sec, nanosec = split_ns(stamp_ns)
        when = self._time_type()
        when.sec(sec)
        when.nanosec(nanosec)
        header = self._header_type()
        header.stamp(when)
        header.frame_id(PELVIS_HEIGHT_TAG)
        message = self._joy_type()
        message.header(header)
        message.axes([float(height)])
        message.buttons([])
        if self._publisher.write(message) is False:
            raise RuntimeError(f"DDS write rejected on {self.resolved_topic!r}")

    def close(self) -> None:
        try:
            self._publisher.stop()
        except Exception as exc:
            logger.warning("Pelvis height DDS stop failed: %s", exc)
