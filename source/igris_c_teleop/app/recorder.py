"""Teleoperation recorder: stores what the robot publishes over DDS while the operator records.

A process of its own, started by ``igris-c-teleop --record`` next to the producer and the stream
(or alone: ``python -m igris_c_teleop.app.recorder --dds_namespace <ns>``)::

    headset record toggle -> producer -> <ns>/vr/controller  -> this recorder
    this recorder          -> <ns>/recording/state           -> stream -> headset HUD

It only reads the robot: ``lowstate``, ``handstate``, ``robotstate``, the commands on the wire
(``lowcmd``, ``handcmd``, ``cmd_vel``) and the selected camera streams. The one topic it writes is
``recording/state`` (display only). Each recording goes to ``<record_root>/<start time>/<NNNN>/``:
``state.jsonl`` rows at ``--state_hz`` with hit-execution's keys, the camera frames as the robot sent
them, ``images.jsonl``, ``camera_info.jsonl`` and ``segment.json`` (recording/writer.py).

Separate from the producer on purpose: camera payloads and file writes cannot disturb the 100 Hz
retargeting loop, and a recorder failure does not stop teleoperation.
"""

from __future__ import annotations

import argparse
import logging
import os
import signal
import time
from pathlib import Path

from ..link.messages.teleop_dds import CONTROLLER_TOPIC as DEFAULT_CONTROLLER_TOPIC
from ..link.messages.teleop_dds import RECORDING_STATE_TOPIC as DEFAULT_RECORDING_STATE_TOPIC
from ..recording.cameras import CameraSelection, format_camera_selection, parse_camera_selection
from ..recording.session import RecorderConfig, RecorderSession, free_bytes
from ..robot.dds.channel import TOPIC_NAMINGS, DdsChannel
from ..robot.dds.cmd_vel import DEFAULT_CMD_VEL_TOPIC
from ..robot.dds.hand_cmd import DEFAULT_HAND_TOPIC
from ..robot.dds.robot_topics import DEFAULT_HANDSTATE_TOPIC, DEFAULT_LOWCMD_TOPIC, RobotTopicNames, RobotTopics
from ..robot.dds.state_readers import DEFAULT_LOWSTATE_TOPIC, DEFAULT_ROBOTSTATE_TOPIC
from ..robot.dds.teleop_signals import ControllerStateSubscriber, RecordingStatePublisher, RecordingStateSubscriber
from ..robot.recording.cameras import CAMERA_STREAMS, DEFAULT_CAMERA_SELECTION
from ..robot.recording.rows import build_state_row

logger = logging.getLogger("igris_c_teleop.recorder")

DEFAULT_RECORD_ROOT = Path("recordings")
DUPLICATE_CHECK_S = 1.5
EXIT_DUPLICATE = 3
GIB = 1024**3


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m igris_c_teleop.app.recorder",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    dds = parser.add_argument_group("igris_c_sdk DDS (same values as the producer)")
    dds.add_argument(
        "--dds_namespace", type=str, required=True, help="Robot-unit namespace: a wrong value fails silently."
    )
    dds.add_argument("--dds_domain_id", type=int, default=0)
    dds.add_argument(
        "--dds_interface",
        type=str,
        default=None,
        help="Pin CycloneDDS to one network interface; unset honours $CYCLONEDDS_URI / defaults.",
    )
    dds.add_argument("--dds_topic_naming", choices=TOPIC_NAMINGS, default="native")

    topics = parser.add_argument_group("topics (bare names, resolved under the namespace)")
    topics.add_argument("--lowstate_dds_topic", type=str, default=DEFAULT_LOWSTATE_TOPIC)
    topics.add_argument("--handstate_dds_topic", type=str, default=DEFAULT_HANDSTATE_TOPIC)
    topics.add_argument("--robotstate_dds_topic", type=str, default=DEFAULT_ROBOTSTATE_TOPIC)
    topics.add_argument("--lowcmd_dds_topic", type=str, default=DEFAULT_LOWCMD_TOPIC)
    topics.add_argument("--hand_dds_topic", type=str, default=DEFAULT_HAND_TOPIC)
    topics.add_argument("--cmd_vel_dds_topic", type=str, default=DEFAULT_CMD_VEL_TOPIC)
    topics.add_argument(
        "--controller_dds_topic",
        type=str,
        default=DEFAULT_CONTROLLER_TOPIC,
        help="Headset record toggle relay of the producer.",
    )
    topics.add_argument(
        "--recording_state_dds_topic",
        type=str,
        default=DEFAULT_RECORDING_STATE_TOPIC,
        help="Recording state this recorder publishes for the headset HUD.",
    )

    record = parser.add_argument_group("recording")
    record.add_argument(
        "--record_root",
        type=Path,
        default=DEFAULT_RECORD_ROOT,
        help="Folder below which <start time>/<NNNN>/ is created per recording.",
    )
    record.add_argument(
        "--record_cameras",
        type=str,
        default=format_camera_selection(DEFAULT_CAMERA_SELECTION),
        metavar="STREAMS",
        help="Comma-separated camera streams to store (eyes_stereo, left_hand, right_hand, d435_color), or 'none' for "
        "state only. Only these are subscribed.",
    )
    record.add_argument("--state_hz", type=float, default=50.0, help="Rows per second in state.jsonl.")
    record.add_argument(
        "--record_image_max_hz",
        type=float,
        default=0.0,
        help="Upper bound of stored frames per second and stream: a frame is kept when its capture time is at least "
        "1/Hz after the last kept one. 0 (default) stores every received frame.",
    )
    record.add_argument(
        "--max_queue", type=int, default=512, help="Rows the writer may be behind before rows are dropped."
    )
    record.add_argument(
        "--min_free_gb", type=float, default=5.0, help="A recording does not start with less free disk space."
    )
    record.add_argument(
        "--drain_timeout", type=float, default=8.0, help="Seconds a shutdown waits for the files of an open recording."
    )
    record.add_argument(
        "--no_duplicate_check",
        action="store_true",
        help="Skip the start-up check for another recorder on this namespace.",
    )

    parser.add_argument(
        "--status_period", type=float, default=5.0, help="Seconds between status lines; 0 disables them."
    )
    parser.add_argument("--log_level", type=str, default="INFO")
    return parser.parse_args(argv)


def _other_recorder_present(channel: DdsChannel, topic: str) -> bool:
    """True when something already publishes the recording state on this namespace."""

    listener = RecordingStateSubscriber(channel.sdk, topic)
    listener.start()
    try:
        deadline = time.monotonic() + DUPLICATE_CHECK_S
        while time.monotonic() < deadline and listener.count == 0:
            time.sleep(0.05)
        return listener.count > 0
    finally:
        listener.stop()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=args.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.state_hz <= 0.0:
        raise SystemExit("--state_hz must be positive.")
    if args.record_image_max_hz < 0.0:
        raise SystemExit("--record_image_max_hz must not be negative.")
    if args.max_queue < 1:
        raise SystemExit("--max_queue must be positive.")
    try:
        selection = CameraSelection(parse_camera_selection(args.record_cameras, CAMERA_STREAMS), table=CAMERA_STREAMS)
    except ValueError as exc:
        raise SystemExit(f"--record_cameras: {exc}") from exc
    record_root = Path(args.record_root).expanduser()
    # Checked now, not at the first recording: a folder that cannot be used ends the start-up.
    try:
        record_root.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise SystemExit(f"--record_root: cannot create {record_root}: {exc}") from exc
    if not os.access(record_root, os.W_OK | os.X_OK):
        raise SystemExit(f"--record_root: {record_root} is not writable.")

    from loop_rate_limiters import RateLimiter

    # Init order: DDS channel -> duplicate check -> state publisher (before any reader) -> robot topic readers ->
    # controller relay reader. Teardown: recordings on disk first, then the readers, the publisher, the channel.
    channel: DdsChannel | None = None
    publisher: RecordingStatePublisher | None = None
    robot: RobotTopics | None = None
    controller: ControllerStateSubscriber | None = None
    session: RecorderSession | None = None
    stop = False

    def _request_stop(signum, frame):  # noqa: ARG001
        nonlocal stop
        stop = True

    try:
        try:
            channel = DdsChannel.create(
                domain_id=args.dds_domain_id,
                namespace=args.dds_namespace,
                topic_naming=args.dds_topic_naming,
                interface=args.dds_interface or "",
            )
        except ValueError as exc:
            raise SystemExit(f"--dds_*: {exc}") from exc
        except (ImportError, RuntimeError) as exc:  # no SDK, or the factory did not initialize
            raise SystemExit(str(exc)) from exc
        state_topic = channel.resolve(args.recording_state_dds_topic)
        if not args.no_duplicate_check and _other_recorder_present(channel, args.recording_state_dds_topic):
            logger.error(
                "Another recorder already publishes %s: not starting a second one (a simulator that records by itself "
                "counts too; --no_duplicate_check skips this check).",
                state_topic,
            )
            return EXIT_DUPLICATE
        publisher = RecordingStatePublisher(channel.sdk, args.recording_state_dds_topic)
        robot = RobotTopics(
            channel,
            names=RobotTopicNames(
                lowstate=args.lowstate_dds_topic,
                handstate=args.handstate_dds_topic,
                robotstate=args.robotstate_dds_topic,
                lowcmd=args.lowcmd_dds_topic,
                handcmd=args.hand_dds_topic,
                cmd_vel=args.cmd_vel_dds_topic,
            ),
            image_max_hz=args.record_image_max_hz,
        )
        controller = ControllerStateSubscriber(channel.sdk, args.controller_dds_topic)
        controller.start()
        session = RecorderSession(
            config=RecorderConfig(
                record_root=record_root,
                state_hz=args.state_hz,
                image_max_hz=args.record_image_max_hz,
                max_queue=args.max_queue,
                min_free_gb=args.min_free_gb,
                drain_timeout_s=args.drain_timeout,
            ),
            topics=robot,
            controller=controller,
            publisher=publisher,
            selection=selection,
            build_row=build_state_row,
            meta=dict(
                namespace=args.dds_namespace,
                domain_id=args.dds_domain_id,
                sdk_version=str(getattr(channel.sdk, "__version__", "?")),
                topics={name: channel.resolve(topic) for name, topic in vars(robot.names).items()},
            ),
        )
        logger.warning(
            "Recorder ready (namespace %r, domain %d): toggle on %s, state on %s; %.0f Hz rows, images %s, cameras %s; "
            "recordings below %s (%.1f GiB free). Read only: nothing here commands the robot.",
            args.dds_namespace,
            args.dds_domain_id,
            channel.resolve(args.controller_dds_topic),
            state_topic,
            args.state_hz,
            "every received frame" if args.record_image_max_hz == 0.0 else f"at most {args.record_image_max_hz:g} Hz",
            format_camera_selection(selection.active),
            session.run_directory,
            free_bytes(record_root) / GIB,
        )

        signal.signal(signal.SIGINT, _request_stop)
        signal.signal(signal.SIGTERM, _request_stop)
        signal.signal(signal.SIGHUP, _request_stop)

        rate = RateLimiter(frequency=args.state_hz, warn=False)
        last_status = time.monotonic()
        while not stop:
            session.tick()
            if args.status_period > 0.0 and time.monotonic() - last_status >= args.status_period:
                last_status = time.monotonic()
                counters = robot.counters()
                cameras_text = ", ".join(f"{name} {counters[name]['received']}" for name in robot.cameras) or "none"
                logger.info(
                    "%s; lowstate %d, lowcmd %d, camera frames received: %s",
                    session.status_line(),
                    counters[robot.names.lowstate]["received"],
                    counters[robot.names.lowcmd]["received"],
                    cameras_text,
                )
            rate.sleep()
    finally:
        # The recordings are closed and on disk before any SDK endpoint is stopped.
        if session is not None:
            session.shutdown()
        if controller is not None:
            controller.stop()
        if robot is not None:
            robot.close()
        if publisher is not None:
            publisher.stop()
        if channel is not None:
            channel.release()
    return 0


__all__ = ["DEFAULT_RECORD_ROOT", "EXIT_DUPLICATE", "main", "parse_args"]

if __name__ == "__main__":
    raise SystemExit(main())
