"""The downlink sender: camera video, calibration and robot state to the headset.

Port 9100 carries framed FlatBuffers downlink packets of vr_link protocol 3
(Hello, Calibration once, then per frame State -> VideoFrame); port 9101
answers a ``CalibrationRequest`` with a ``Calibration`` or, when there is none
to serve, a ``CalibrationUnavailable``. With ``head_rgb.enable`` a second video
stream (``VideoFrame.stream = HeadRgb``, the head colour camera's DDS topic) is
encoded on its own thread and interleaved on 9100 without State records.

Since protocol 3.1 the headset may send on 9100 too (Hello, then
``StreamControl``): the stereo video is left out while it asks for none (State
records keep flowing) and the head stream runs only while it asks for it
(``head_rgb.enable: request``). The producer's ``teleop/retarget_preview`` DDS
samples are relayed as ``RetargetPreview`` records, and a discovery ``Beacon``
is broadcast on UDP 9103 (``beacon`` section, ``--no-beacon``).

The camera frames and the robot state always come from DDS; ``--target`` picks
the ``targets.<name>`` overrides of the config file (calibration provider and
the source kind shown on the headset HUD)::

    python -m igris_c_teleop.app.stream --target robot   --dds-namespace igris_c_<unit>
    python -m igris_c_teleop.app.stream --target mujoco  --dds-namespace igris_c_<unit>
    python -m igris_c_teleop.app.stream --target isaac   --dds-namespace igris_c_<unit>

``igris-c-teleop`` (``pixi run teleop``) starts it as the ``stream`` child.

Calibration providers (``calibration.provider``): ``yaml`` / ``json`` serve a
file (measured hardware calibration, written by ``tools/calibrate_cams.py``
under ``<repo>/data/calibration``); ``ideal_from_config`` computes the ideal
model from ``calibration.ideal`` and the stream's frame size.
``calibration.ideal.model`` selects the rendered projection: ``pinhole`` (fovy ->
fx, tan-series k; MuJoCo) or ``fisheye_equidistant`` (focal_px, k = 0; Isaac Sim).
"""

from __future__ import annotations

import argparse
import logging
import signal
import socket
import threading
from typing import List, Optional, Sequence

from ..downlink.config import HEAD_RGB_MODES, EncoderConfig, parse_head_rgb_mode, resolve_config_path
from ..downlink.pump import REQUEST_GATE, REQUEST_IGNORE, REQUEST_SUBSCRIBE, StreamPump
from ..downlink.robot_state import DdsStateBuffers, RobotStateAssembler, SignalsProvider
from ..link.calibration.ideal import ideal_stereo_fisheye_from_focal, ideal_stereo_from_fovy
from ..link.calibration.schema import CalibrationNotReady
from ..link.messages.beacon import BeaconInfo
from ..link.messages.video import VideoStream
from ..link.network.beacon import BeaconSender
from ..link.network.calibration_server import (
    CalibrationProvider,
    CalibrationServer,
    json_file_provider,
    not_configured_provider,
    yaml_file_provider,
)
from ..link.network.tcp_server import DownlinkTcpServer
from ..link.video.encoder import resolve_h264_encoder
from ..robot.camera import DdsCameraSource
from .stream_config import PumpConfig, load_pump_config
from .targets import DEFAULT_TARGET, TARGETS

logger = logging.getLogger("igris_c_teleop.stream")

READ_TIMEOUT_SEC = 1.0


class DdsRuntime:
    """The process-wide DDS participant plus the robot-state, recording-state and feedback subscriptions."""

    def __init__(self, cfg: PumpConfig) -> None:
        from ..link.utils.time_sync import StampedRingBuffer
        from ..robot.dds.channel import DdsChannel, pinned_interfaces
        from ..robot.dds.subscribers import start_state_subscriptions
        from ..robot.dds.teleop_signals import MotionFeedbackSubscriber, RecordingStateSubscriber

        self.channel = DdsChannel.create(
            domain_id=cfg.dds.domain_id,
            namespace=cfg.dds.namespace,
            topic_naming=cfg.dds.topic_naming,
            config_uri=cfg.dds.config_uri,
        )
        cap = cfg.dds.buffer_capacity
        self.buffers = DdsStateBuffers(
            actual=StampedRingBuffer(cap, name="actual"),
            reference=StampedRingBuffer(cap, name="reference"),
            hand_actual=StampedRingBuffer(cap, name="hand_actual"),
            hand_command=StampedRingBuffer(cap, name="hand_command"),
        )
        self.subscriptions = start_state_subscriptions(
            self.channel, cfg.dds.topics, self.buffers, needed=cfg.dds_subscriptions()
        )
        # Signals.recording from the recorder's recording/state topic, Signals.converging /
        # arm_hold_* from the teleop producer's teleop/motion_feedback topic (messages.teleop_dds).
        self.recording_state = None
        self.motion_feedback = None
        self.retarget_preview = None
        self._sdk_topics = cfg.dds.topics
        self.interface = pinned_interfaces(cfg.dds.config_uri)
        try:
            if cfg.signals.recording == "dds":
                self.recording_state = RecordingStateSubscriber(self.channel.sdk, cfg.dds.topics.recording_state)
                self.recording_state.start()
            if cfg.signals.motion_feedback == "dds":
                self.motion_feedback = MotionFeedbackSubscriber(self.channel.sdk, cfg.dds.topics.motion_feedback)
                self.motion_feedback.start()
        except Exception:
            self.close()
            raise

    def start_preview_relay(self, server: DownlinkTcpServer) -> None:
        """Relay the producer's ``teleop/retarget_preview`` samples to the headset as RetargetPreview records."""

        from ..robot.dds.teleop_signals import RetargetPreviewSubscriber

        self.retarget_preview = RetargetPreviewSubscriber(
            self.channel.sdk, self._sdk_topics.retarget_preview, on_sample=server.send_preview
        )
        self.retarget_preview.start()

    def close(self) -> None:
        if self.retarget_preview is not None:
            self.retarget_preview.stop()
        if self.motion_feedback is not None:
            self.motion_feedback.stop()
        if self.recording_state is not None:
            self.recording_state.stop()
        for sub in self.subscriptions:
            sub.stop()
        self.channel.release()


def build_source(cfg: PumpConfig, dds: DdsRuntime) -> DdsCameraSource:
    """The stereo camera's DDS topic, resized to ``eyes_stereo.resolution``."""

    return DdsCameraSource(
        dds.channel, cfg.dds.camera_topic, frame_id=cfg.dds.frame_id, width=cfg.stream.width, height=cfg.stream.height
    )


def build_head_source(cfg: PumpConfig, dds: DdsRuntime) -> DdsCameraSource:
    """The head colour camera's DDS topic, resized to ``head_rgb.resolution``."""

    head = cfg.head_rgb
    return DdsCameraSource(dds.channel, head.camera_topic, frame_id=head.frame_id, width=head.width, height=head.height)


def build_head_pump(cfg: PumpConfig, dds: DdsRuntime, server: DownlinkTcpServer, *, verbose: bool) -> StreamPump:
    """Video-only pump for ``VideoStream.HEAD_RGB``: no calibration, state or heartbeat providers.

    With ``head_rgb.enable: request`` it subscribes the camera topic and sends
    only while the connected headset asks for the stream; with ``on`` always.
    """

    head = cfg.head_rgb
    encoder_cfg = EncoderConfig(codec=cfg.encoder.codec, bitrate=head.bitrate, gop=head.gop, fps=head.fps)
    return StreamPump(
        build_head_source(cfg, dds),
        server,
        encoder_cfg=encoder_cfg,
        read_timeout=READ_TIMEOUT_SEC,
        verbose=verbose,
        stream_id=VideoStream.HEAD_RGB,
        request_mode=REQUEST_SUBSCRIBE if head.on_request else REQUEST_IGNORE,
    )


def calibration_not_configured_reason(cfg: PumpConfig) -> Optional[str]:
    """Why this configuration has no calibration source, or None when it has one."""

    cal = cfg.calibration
    if not cal.enable:
        return "calibration is disabled in the stream config (calibration.enable)"
    if cal.provider == "yaml" and cal.yaml_path is None:
        return "no calibration file is configured (calibration.yaml)"
    if cal.provider == "json" and cal.json_path is None:
        return "no calibration file is configured (calibration.json)"
    return None


def build_calibration_provider(cfg: PumpConfig, source: DdsCameraSource) -> Optional[CalibrationProvider]:
    cal = cfg.calibration
    if not cal.enable:
        return None
    if cal.provider == "yaml":
        if cal.yaml_path is None:
            logger.info("Calibration enabled but no yaml source configured; skipping")
            return None
        return yaml_file_provider(cal.yaml_path, image_width=cal.image_width, image_height=cal.image_height)
    if cal.provider == "json":
        if cal.json_path is None:
            logger.info("Calibration enabled but no json source configured; skipping")
            return None
        return json_file_provider(cal.json_path, image_width=cal.image_width, image_height=cal.image_height)

    def from_config():
        size = source.frame_size
        if size is None:
            raise CalibrationNotReady("source frame size unknown yet")
        width, height = size
        rig = cal.ideal
        if rig.model == "fisheye_equidistant":
            return ideal_stereo_fisheye_from_focal(
                width // 2, height, rig.focal_px, rig.toe_out_deg, rig.baseline_mm, cx=rig.cx, cy=rig.cy
            )
        return ideal_stereo_from_fovy(width // 2, height, rig.fovy_deg, rig.toe_out_deg, rig.baseline_mm)

    return from_config


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="python -m igris_c_teleop.app.stream",
        description="Downlink sender: stereo H.264 + calibration + robot state from DDS to the headset",
    )
    p.add_argument(
        "--target",
        choices=TARGETS,
        default=DEFAULT_TARGET,
        help="which targets.<name> block of the config applies (calibration provider, HUD source kind)",
    )
    p.add_argument(
        "--config",
        default=None,
        metavar="PATH",
        help="config YAML (default: $VR_LINK_STREAM_CONFIG or the packaged link/configs/stream.yaml)",
    )
    p.add_argument("--port", type=int, default=None, help="override tcp.port")
    p.add_argument("--calibration-port", type=int, default=None, help="override calibration.port")
    p.add_argument("--encoder", default=None, help="override tcp.encoder (libx264, h264_nvenc, h264_vaapi, ...)")
    p.add_argument("--dds-namespace", default=None, help="override dds.namespace")
    p.add_argument("--dds-domain", type=int, default=None, help="override dds.domain_id")
    p.add_argument("--max-fps", type=float, default=None, help="pace the stream to this rate (default: source rate)")
    p.add_argument(
        "--head-rgb",
        choices=HEAD_RGB_MODES,
        default=None,
        help="override head_rgb.enable: the second video stream (VideoFrame.stream = HeadRgb) from the head colour "
        "camera's DDS topic. request = only while the headset asks for it (StreamControl, vr_link 3.1), on = always, "
        "off = never",
    )
    p.add_argument(
        "--uplink-port",
        type=int,
        default=None,
        help="override beacon.uplink_port: the producer's uplink port announced in the discovery beacon",
    )
    p.add_argument("--no-beacon", action="store_true", help="do not broadcast the discovery beacon (beacon.enable)")
    p.add_argument("-v", "--verbose", action="store_true", help="log every packet")
    return p.parse_args(argv)


def apply_overrides(cfg: PumpConfig, args: argparse.Namespace) -> PumpConfig:
    """Command-line overrides on top of the config file (None = keep the file's value)."""

    if args.port is not None:
        cfg.stream.port = args.port
    if args.calibration_port is not None:
        cfg.calibration.port = args.calibration_port
    if args.encoder is not None:
        cfg.encoder.codec = args.encoder
    if args.dds_namespace is not None:
        cfg.dds.namespace = args.dds_namespace
    if args.dds_domain is not None:
        cfg.dds.domain_id = args.dds_domain
    if args.head_rgb is not None:
        cfg.head_rgb.mode = parse_head_rgb_mode(args.head_rgb)
    if args.uplink_port is not None:
        cfg.beacon.uplink_port = args.uplink_port
    if args.no_beacon:
        cfg.beacon.enable = False
    return cfg


def build_beacon(cfg: PumpConfig, server: DownlinkTcpServer) -> BeaconSender:
    """The discovery beacon of this configuration (host name unless ``beacon.name`` is set)."""

    info = BeaconInfo(
        name=cfg.beacon.name or socket.gethostname(),
        source=cfg.signals.source,
        downlink_port=server.port,
        calibration_port=cfg.calibration.port,
        uplink_port=cfg.beacon.uplink_port,
    )
    return BeaconSender(info, port=cfg.beacon.port, period_s=cfg.beacon.period_s, interfaces=cfg.beacon.interfaces)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    config_path = resolve_config_path(args.config)
    logger.info("Loading config from %s (target %s)", config_path, args.target)
    cfg = apply_overrides(load_pump_config(config_path, args.target), args)
    if not cfg.enable_stereo:
        logger.info("eyes_stereo disabled by config; nothing to stream")
        return
    if not cfg.dds.namespace:
        raise SystemExit("dds.namespace is required (config or --dds-namespace)")

    closers: List = []
    stop = threading.Event()

    def on_signal(_signum, _frame):
        logger.info("Shutting down.")
        stop.set()

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)

    try:
        try:
            dds = DdsRuntime(cfg)
        except ImportError as error:
            raise SystemExit(f"{error}\nThe stream needs igris_c_sdk for the camera and robot-state topics.") from error
        closers.append(dds.close)
        source = build_source(cfg, dds)
        provider = build_calibration_provider(cfg, source)
        server = DownlinkTcpServer(host=cfg.stream.host, port=cfg.stream.port, send_calibration=provider is not None)
        # Port 9101 always answers (3.1): without a calibration source the reply is CalibrationUnavailable
        # (NotConfigured), so the headset can say why instead of reporting a refused connection.
        not_configured = calibration_not_configured_reason(cfg)
        if provider is None:
            logger.info("No calibration to serve: %s", not_configured or "no provider")
        calibration_server = CalibrationServer(
            provider or not_configured_provider(not_configured or "no calibration source on this PC"),
            host=cfg.calibration.host,
            port=cfg.calibration.port,
            request_timeout=cfg.calibration.request_timeout,
        )
        assembler = RobotStateAssembler(cfg.robot_state, cfg.tolerances, dds.buffers)
        signals = SignalsProvider(
            cfg.signals,
            recording_state=dds.recording_state,
            motion_feedback=dds.motion_feedback,
            dds_domain_id=cfg.dds.domain_id,
            dds_namespace=cfg.dds.namespace,
            dds_interface=dds.interface,
        )

        server.start()
        closers.append(server.stop)
        calibration_server.start()
        closers.append(calibration_server.stop)
        if cfg.signals.retarget_preview == "dds":
            dds.start_preview_relay(server)
        if cfg.beacon.enable:
            beacon = build_beacon(cfg, server)
            beacon.start()
            closers.append(beacon.stop)

        cfg.encoder.codec = resolve_h264_encoder(cfg.encoder.codec)
        has_state = not cfg.robot_state.is_empty()
        pump = StreamPump(
            source,
            server,
            encoder_cfg=cfg.encoder,
            max_fps=args.max_fps,
            calibration=provider,
            read_timeout=READ_TIMEOUT_SEC,
            verbose=args.verbose,
            robot_state=(lambda frame: assembler.assemble(frame.capture_ns)) if has_state else None,
            signals=lambda frame: signals.sample(),
            stats_text=assembler.format_stats if has_state else None,
            # No frames (NO CAMERA target, camera down): keep the headset HUD fed with state-only records.
            robot_state_now=assembler.assemble if has_state else None,
            signals_now=signals.sample,
            # A headset that does not want the video (StreamControl.eyes false) gets each frame's State alone.
            request_mode=REQUEST_GATE,
        )
        if cfg.head_rgb.enable:
            head_pump = build_head_pump(cfg, dds, server, verbose=args.verbose)

            def run_head_pump() -> None:
                try:
                    head_pump.run(stop)
                except Exception:  # noqa: BLE001 - the stereo stream keeps running without the head stream
                    logger.exception("head_rgb pump failed; the head stream is down until restart")

            head_thread = threading.Thread(target=run_head_pump, name="head-rgb-pump", daemon=True)
            head_thread.start()
            closers.append(lambda: head_thread.join(timeout=5.0))
            logger.info(
                "head_rgb stream from %s (%dx%d, %s fps): %s",
                cfg.head_rgb.camera_topic,
                cfg.head_rgb.width,
                cfg.head_rgb.height,
                cfg.head_rgb.fps,
                "subscribed and sent only while the headset asks for it (StreamControl)"
                if cfg.head_rgb.on_request
                else "always sent",
            )
        logger.info(
            "Listening on %s:%d (target %s, encoder %s, robot_state %s, reference_topic %s). "
            "Waiting for headset...",
            cfg.stream.host,
            server.port,
            args.target,
            cfg.encoder.codec,
            cfg.robot_state,
            cfg.reference_topic,
        )
        pump.run(stop)
    finally:
        stop.set()  # also ends the head pump thread when the stereo pump raised
        for close in reversed(closers):
            try:
                close()
            except Exception:  # noqa: BLE001
                logger.exception("shutdown step failed")


if __name__ == "__main__":
    main()
