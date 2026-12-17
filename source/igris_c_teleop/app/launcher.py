"""One-command teleoperation session: the downlink sender next to the producer.

Starts two child processes of this pixi env with one DDS namespace/domain for both:

  1. ``stream`` (``igris_c_teleop.app.stream``): camera + calibration + frame-matched
     robot state to the headset (ports 9100/9101), all read from DDS. The target picks the
     ``targets.<name>`` block of the packaged ``link/configs/stream.yaml``: robot -> measured
     calibration from ``<repo>/data/calibration``, mujoco / isaac -> the simulator's ideal
     camera model.
  2. the producer retargets the headset uplink on port 9102 and publishes over SDK DDS.
     Every argument this launcher does not know is passed to it unchanged (``--measure_fps``,
     ``--finger_source``, ...).
  3. with ``--record``, the recorder (``igris_c_teleop.app.recorder``): it stores what the robot
     publishes over DDS while the operator records (headset record toggle, relayed by the producer
     on ``vr/controller``) and reports ``recording/state`` for the headset HUD. Read only.

Separate processes on purpose: the video encoder cannot stall the 100 Hz retargeting
loop and a crash on one side cannot take the other down silently. The launcher
forwards SIGINT/SIGTERM to the children and exits when the stream or the producer exits, stopping
the others first (SIGINT, then SIGTERM after ``--grace`` seconds, then SIGKILL). The recorder is
not essential: when it exits after its start-up, the session goes on without recording.

The robot-command semantics are unchanged: the producer's DDS outputs and the ROBROS
hardware approval and verification procedure in README.md apply exactly as when it is
started alone with ``pixi run producer``.
"""

from __future__ import annotations

import argparse
import logging
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Mapping, Sequence

from ..recording.cameras import format_camera_selection, parse_camera_selection
from ..robot.dds.channel import TOPIC_NAMINGS, cyclonedds_xml
from ..robot.recording.cameras import CAMERA_STREAMS
from .targets import DEFAULT_TARGET, TARGETS

logger = logging.getLogger("igris_c_teleop.launcher")

STREAM_CHILD = "stream"
STREAM_MODULE = "igris_c_teleop.app.stream"
STREAM_CONFIG_FILE = "stream.yaml"
# Same-PC simulator defaults (loopback DDS interface, no local viewer, NVENC encoder) apply to these
# targets only; every other target runs exactly as without them.
SIM_DEFAULTS_TARGETS = ("isaac",)
SIM_DEFAULT_ENCODER = "h264_nvenc"
DEFAULT_GRACE_SEC = 5.0
_POLL_SEC = 0.2
# A recorder that exits this soon after its start has a set-up problem (record folder, a second
# recorder on the namespace): the session stops so that it is not run without recording unnoticed.
RECORDER_STARTUP_SEC = 10.0
# Producer topic options the recorder reads too: an override is passed to both.
RECORDER_SHARED_OPTIONS = (
    "--hand_dds_topic",
    "--cmd_vel_dds_topic",
    "--controller_dds_topic",
    "--lowstate_dds_topic",
    "--robotstate_dds_topic",
)
# Producer options that switch off what the recorder depends on.
RECORDER_BLOCKING_OPTIONS = ("--reference_only", "--no_controller_dds")


@dataclass(frozen=True)
class ChildCommand:
    name: str
    argv: list[str]
    env: dict[str, str] = field(default_factory=dict)
    essential: bool = True  # its exit ends the session
    startup_s: float = 0.0  # a non-essential child that exits within this time ends the session too


def packaged_stream_config(filename: str = STREAM_CONFIG_FILE) -> Path:
    """Path of the stream config shipped in this package's ``link/configs`` (editable or wheel)."""

    return Path(str(resources.files("igris_c_teleop.link") / "configs" / filename))


def parse_args(argv: Sequence[str] | None = None) -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        prog="igris-c-teleop",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Unknown arguments are forwarded to the producer (python -m igris_c_teleop --help).",
    )
    dds = parser.add_argument_group("DDS (shared by both processes)")
    dds.add_argument(
        "--dds_namespace", type=str, required=True, help="Robot-unit namespace (igris_c configs/robot/*.yaml)."
    )
    dds.add_argument("--dds_domain_id", type=int, default=0)
    dds.add_argument(
        "--dds_interface",
        type=str,
        default=None,
        help="Pin CycloneDDS to one network interface for both processes (defaults to 'lo' on --target isaac when $CYCLONEDDS_URI is unset).",
    )
    dds.add_argument(
        "--dds_topic_naming",
        choices=TOPIC_NAMINGS,
        default="native",
        help="Forwarded to the producer. The stream reads it from its config file only, so a non-native value "
        "needs --stream_config with a matching dds.topic_naming.",
    )

    stream = parser.add_argument_group("stream (downlink to the headset)")
    stream.add_argument(
        "--target",
        choices=TARGETS,
        default=DEFAULT_TARGET,
        help="What the session drives: picks the calibration the stream serves to the headset and, forwarded to "
        "the producer, the default DDS reference format.",
    )
    stream.add_argument(
        "--stream_config",
        type=Path,
        default=None,
        help="Stream --config override (default: the packaged link/configs/stream.yaml; --target selects its "
        "targets.<name> block).",
    )
    stream.add_argument(
        "--stream_encoder", type=str, default=None, help="Stream --encoder override (libx264, h264_nvenc, ...)."
    )
    stream.add_argument("--stream_max_fps", type=float, default=None, help="Stream --max-fps.")
    stream.add_argument(
        "--head_rgb",
        choices=("request", "on", "off"),
        default=None,
        help="Stream --head-rgb: the second video stream (head colour camera, VideoFrame.stream = HeadRgb) on top "
        "of the config file's head_rgb.enable (packaged config: request = only while the headset asks for it).",
    )
    stream.add_argument(
        "--no_beacon",
        action="store_true",
        help="Stream --no-beacon: no discovery broadcast on UDP 9103 (the headset then needs the PC's IP typed in).",
    )
    stream.add_argument("--no_stream", action="store_true", help="Producer only (same as pixi run producer).")
    stream.add_argument(
        "--viewer",
        choices=("auto", "on", "off"),
        default="auto",
        help="Producer MuJoCo viewer: 'auto' (default) disables the local viewer on --target isaac.",
    )

    record = parser.add_argument_group("recorder (robot state, commands and camera frames from DDS; read only)")
    record.add_argument(
        "--record",
        action="store_true",
        help="Also start the recorder: the headset's record toggle starts and stops a recording, the HUD shows the "
        "state. Subscribes the selected robot camera streams for the whole session.",
    )
    record.add_argument(
        "--record_root",
        type=Path,
        default=None,
        help="Recorder --record_root (default: recordings/ in the working directory).",
    )
    record.add_argument(
        "--record_cameras",
        type=str,
        default=None,
        metavar="STREAMS",
        help="Recorder --record_cameras: comma-separated camera streams, or 'none' (default: eyes_stereo,left_hand,right_hand).",
    )
    record.add_argument(
        "--record_image_max_hz",
        type=float,
        default=None,
        help="Recorder --record_image_max_hz (default 0: every received frame).",
    )

    parser.add_argument(
        "--grace",
        type=float,
        default=DEFAULT_GRACE_SEC,
        help="Seconds between SIGINT and SIGTERM when stopping a child.",
    )
    parser.add_argument("--dry_run", action="store_true", help="Print the command lines and exit.")
    parser.add_argument("--log_level", type=str, default="INFO")
    args, producer_args = parser.parse_known_args(argv)
    return args, list(producer_args)


def build_commands(
    args: argparse.Namespace,
    producer_args: Sequence[str],
    *,
    environ: Mapping[str, str] | None = None,
) -> list[ChildCommand]:
    """The child command lines, stream first. Pure (no process is started)."""

    env_map = os.environ if environ is None else environ
    sim_defaults = args.target in SIM_DEFAULTS_TARGETS
    interface = args.dds_interface
    if interface is None and sim_defaults and not env_map.get("CYCLONEDDS_URI"):
        interface = "lo"
    try:
        child_env = {"CYCLONEDDS_URI": cyclonedds_xml(interface)} if interface else {}
    except ValueError as exc:
        raise SystemExit(f"--dds_interface: {exc}") from exc

    python = sys.executable
    commands: list[ChildCommand] = []
    if not args.no_stream:
        if args.stream_config is not None:
            config = Path(args.stream_config)
        elif args.dds_topic_naming != "native":
            raise SystemExit(
                f"--dds_topic_naming {args.dds_topic_naming} needs --stream_config: the stream takes topic_naming "
                "from its config file (dds.topic_naming) and has no CLI override."
            )
        else:
            config = packaged_stream_config()
        stream_argv = [
            python,
            "-m",
            STREAM_MODULE,
            "--target",
            args.target,
            "--config",
            str(config),
            "--dds-namespace",
            args.dds_namespace,
            "--dds-domain",
            str(args.dds_domain_id),
        ]
        encoder = args.stream_encoder or (SIM_DEFAULT_ENCODER if sim_defaults else None)
        if encoder:
            stream_argv += ["--encoder", encoder]
        if args.stream_max_fps:
            stream_argv += ["--max-fps", str(args.stream_max_fps)]
        if args.head_rgb:
            stream_argv += ["--head-rgb", args.head_rgb]
        if args.no_beacon:
            stream_argv.append("--no-beacon")
        pose_port = _option_value(producer_args, "--pose_port")
        if pose_port is not None:
            # The beacon announces the producer's uplink port; keep it equal to a non-default --pose_port.
            stream_argv += ["--uplink-port", pose_port]
        commands.append(ChildCommand(STREAM_CHILD, stream_argv, dict(child_env)))

    producer_argv = [
        python,
        "-m",
        "igris_c_teleop",
        "--target",
        args.target,
        "--dds_namespace",
        args.dds_namespace,
        "--dds_domain_id",
        str(args.dds_domain_id),
        "--dds_topic_naming",
        args.dds_topic_naming,
    ]
    if interface and "--dds_interface" not in producer_args:
        producer_argv += ["--dds_interface", interface]
    disable_viewer = args.viewer == "off" or (args.viewer == "auto" and sim_defaults)
    if disable_viewer and "--no_viewer" not in producer_args:
        producer_argv.append("--no_viewer")
    producer_argv.extend(producer_args)
    commands.append(ChildCommand("producer", producer_argv, dict(child_env)))

    if not args.record:
        for option in ("record_root", "record_cameras", "record_image_max_hz"):
            if getattr(args, option) is not None:
                raise SystemExit(f"--{option} needs --record.")
        return commands
    for option in RECORDER_BLOCKING_OPTIONS:
        if option in producer_args:
            raise SystemExit(f"--record needs the producer's controller relay on DDS: it cannot run with {option}.")
    recorder_argv = [
        python,
        "-m",
        "igris_c_teleop.app.recorder",
        "--dds_namespace",
        args.dds_namespace,
        "--dds_domain_id",
        str(args.dds_domain_id),
        "--dds_topic_naming",
        args.dds_topic_naming,
    ]
    if interface:
        recorder_argv += ["--dds_interface", interface]
    if args.record_root is not None:
        recorder_argv += ["--record_root", str(args.record_root)]
    if args.record_cameras is not None:
        try:
            cameras = parse_camera_selection(args.record_cameras, CAMERA_STREAMS)
        except ValueError as exc:
            raise SystemExit(f"--record_cameras: {exc}") from exc
        recorder_argv += ["--record_cameras", format_camera_selection(cameras)]
    if args.record_image_max_hz is not None:
        if args.record_image_max_hz < 0.0:
            raise SystemExit("--record_image_max_hz must not be negative.")
        recorder_argv += ["--record_image_max_hz", str(args.record_image_max_hz)]
    for option in RECORDER_SHARED_OPTIONS:
        value = _option_value(producer_args, option)
        if value is not None:
            recorder_argv += [option, value]
    commands.append(
        ChildCommand("recorder", recorder_argv, dict(child_env), essential=False, startup_s=RECORDER_STARTUP_SEC)
    )
    return commands


def _option_value(argv: Sequence[str], option: str) -> str | None:
    """Value of ``--option value`` or ``--option=value`` in ``argv``; None when it is not given."""

    for index, item in enumerate(argv):
        if item == option and index + 1 < len(argv):
            return argv[index + 1]
        if item.startswith(option + "="):
            return item[len(option) + 1 :]
    return None


def _signal_child(proc: subprocess.Popen, sig: signal.Signals) -> None:
    if proc.poll() is None:
        try:
            proc.send_signal(sig)
        except ProcessLookupError:
            pass


def _stop_children(children: dict[str, subprocess.Popen], grace: float) -> None:
    """SIGINT every live child, SIGTERM the survivors after ``grace`` s, SIGKILL after another ``grace`` s."""

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGKILL):
        for proc in children.values():
            _signal_child(proc, sig)
        deadline = time.monotonic() + grace
        while time.monotonic() < deadline and any(p.poll() is None for p in children.values()):
            time.sleep(_POLL_SEC)
        if all(p.poll() is not None for p in children.values()):
            return


def run_supervised(commands: Sequence[ChildCommand], *, grace: float = DEFAULT_GRACE_SEC) -> int:
    """Run the children until an essential one exits or a stop signal arrives; return the exit code.

    The code is the code of the child that ended the session, or 130 after an operator
    SIGINT/SIGTERM while every essential child was still running. A non-essential child
    (the recorder) ends the session only when it exits within its ``startup_s``; later its
    exit is logged and the others keep running. Children inherit stdin/stdout/stderr, so
    their logs interleave on the launcher's terminal with their own logger prefixes.
    """

    if not commands:
        raise ValueError("no commands to supervise")
    stop_requested = False

    def _request_stop(signum, frame):  # noqa: ARG001
        nonlocal stop_requested
        stop_requested = True

    previous = {sig: signal.signal(sig, _request_stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    children: dict[str, subprocess.Popen] = {}
    by_name = {command.name: command for command in commands}
    started_at: dict[str, float] = {}
    dismissed: set[str] = set()  # non-essential children that exited after their start-up
    exit_code = 0
    try:
        for command in commands:
            logger.info("starting %s: %s", command.name, " ".join(command.argv))
            child_env = {**os.environ, **command.env}
            children[command.name] = subprocess.Popen(command.argv, env=child_env)
            started_at[command.name] = time.monotonic()
        while True:
            ending = None
            for name, proc in children.items():
                if name in dismissed or proc.poll() is None:
                    continue
                command = by_name[name]
                if command.essential or time.monotonic() - started_at[name] < command.startup_s:
                    ending = (name, proc.returncode)
                    break
                dismissed.add(name)
                logger.error("%s exited with code %d; the session continues without it", name, proc.returncode)
            if ending is not None:
                name, code = ending
                exit_code = int(code)
                logger.warning("%s exited with code %d; stopping the other processes", name, code)
                break
            if stop_requested:
                exit_code = 130
                logger.info("stop requested; stopping the processes")
                break
            time.sleep(_POLL_SEC)
    finally:
        _stop_children(children, grace)
        for name, proc in children.items():
            logger.info("%s finished with code %s", name, proc.returncode)
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    return exit_code


def main(argv: Sequence[str] | None = None) -> int:
    args, producer_args = parse_args(argv)
    logging.basicConfig(level=args.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    commands = build_commands(args, producer_args)
    if args.dry_run:
        for command in commands:
            print(f"{command.name}: {' '.join(command.argv)}")
        return 0
    return run_supervised(commands, grace=args.grace)


__all__ = [
    "ChildCommand",
    "DEFAULT_TARGET",
    "STREAM_CHILD",
    "STREAM_MODULE",
    "build_commands",
    "main",
    "packaged_stream_config",
    "parse_args",
    "run_supervised",
]
