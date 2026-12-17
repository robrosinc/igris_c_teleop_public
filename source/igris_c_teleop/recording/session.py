"""The recorder's loop body: record toggles become recordings, and the recording state is reported.

One ``tick`` per recorder period:

* the newest ``vr/controller`` sample (headset record toggle counter, relayed by the producer) goes
  through ``link.messages.teleop_dds.RecordToggleTracker``; one toggle starts a recording or ends the open one;
* while a recording is open, one row with the newest robot state and the camera frames that arrived
  since the last tick is handed to the writer (never blocking);
* ``recording/state`` is published on every change and once per ``state_period_s``, which is what
  the stream shows on the headset.

No SDK and no robot facts here: the topic readers, the controller subscriber, the state publisher and the
row format (``build_row``) are passed in; the camera table comes with the selection.
"""

from __future__ import annotations

import logging
import shutil
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..link.messages.teleop_dds import RecordingStateSample, RecordToggleTracker

from .cameras import CameraSelection, format_camera_selection
from .writer import DEFAULT_MAX_QUEUE, SegmentWriter

logger = logging.getLogger("igris_c_teleop.recording")

GIB = 1024**3
END_OPERATOR = "operator"
END_SHUTDOWN = "shutdown"
END_WRITER_FAILED = "writer_failed"
END_DISK_LOW = "disk_low"


@dataclass(frozen=True)
class RecorderConfig:
    record_root: Path
    state_hz: float = 50.0  # rows per second
    image_max_hz: float = 0.0  # stored frames per second and stream; 0 stores every received frame
    max_queue: int = DEFAULT_MAX_QUEUE
    min_free_gb: float = 5.0  # a recording does not start below this free space
    stop_free_gb: float = 1.0  # an open recording is closed below this free space
    state_period_s: float = 0.1  # recording/state keepalive (the stream drops the flag after 1 s of silence)
    controller_timeout_s: float = 1.0  # vr/controller silent this long: the toggle baseline is taken again
    disk_check_period_s: float = 1.0
    drain_timeout_s: float = 8.0  # shutdown waits this long for the writers


def free_bytes(path: Path) -> int:
    """Free space of the filesystem that holds ``path`` (the nearest existing parent decides)."""

    probe = Path(path).expanduser().resolve()
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    return shutil.disk_usage(probe).free


class RecorderSession:
    """Turns record toggles into recordings below ``<record_root>/<run>/<NNNN>``."""

    def __init__(
        self,
        *,
        config: RecorderConfig,
        topics: Any,  # robot.dds.robot_topics.RobotTopics
        controller: Any,  # link ControllerStateSubscriber: latest() -> (sample, received monotonic), count
        publisher: Any,  # link RecordingStatePublisher: publish(RecordingStateSample)
        selection: CameraSelection,
        build_row: Callable[..., dict[str, Any]],  # robot.recording.rows.build_state_row
        meta: Mapping[str, Any] | None = None,
        clock: Callable[[], float] = time.monotonic,
        wall_ns: Callable[[], int] = time.time_ns,
        writer_factory: Callable[..., Any] = SegmentWriter,
        disk_free: Callable[[Path], int] = free_bytes,
        run_name: str | None = None,
    ) -> None:
        self.config = config
        self.topics = topics
        self.controller = controller
        self.publisher = publisher
        self.selection = selection
        self._build_row = build_row
        self._meta = dict(meta or {})
        self._clock = clock
        self._wall_ns = wall_ns
        self._writer_factory = writer_factory
        self._disk_free = disk_free
        self.run_directory = Path(config.record_root) / (run_name or time.strftime("%Y%m%dT%H%M%S"))
        self._tracker = RecordToggleTracker()
        self._seen: int | None = None  # controller.count of the last sample given to the tracker
        self._controller_silent = True
        self._writer: Any = None
        self._closing: list[tuple[int, Any]] = []
        self._index = 0
        self._last_state: tuple[bool, int] | None = None
        self._last_state_at = 0.0
        self._last_disk_check = 0.0
        self.toggles = 0
        self.started = 0
        self.stopped = 0
        self.refused = 0
        self.rows_dropped = 0
        self.states_published = 0
        self.states_rejected = 0
        self.topics.set_cameras(self._streams())

    @property
    def recording(self) -> bool:
        return self._writer is not None

    @property
    def segment_index(self) -> int | None:
        return self._index if self.recording else None

    def _streams(self) -> list[Any]:
        return self.selection.streams()

    def tick(self) -> None:
        now = self._clock()
        self._reap()
        if not self.recording and self.selection.apply_pending():
            # A requested camera selection takes effect between recordings: its subscriptions are up
            # before the next one starts.
            self.topics.set_cameras(self._streams())
            logger.warning("Camera selection is now %s", format_camera_selection(self.selection.active))
        if self._poll_toggle(now):
            self.toggles += 1
            if self.recording:
                self._stop(END_OPERATOR)
            else:
                self._start(now)
        if self.recording:
            if self._writer.failed:
                self._stop(END_WRITER_FAILED)
            elif self._disk_low(now):
                self._stop(END_DISK_LOW)
            elif not self._writer.record(
                self.topics.snapshot(), self.topics.take_frames(), self.topics.camera_info(), now=now
            ):
                self.rows_dropped += 1
                if self.rows_dropped in (1, 10, 100) or self.rows_dropped % 1000 == 0:
                    logger.warning(
                        "Recording %04d: row dropped, the writer is behind (%d so far)", self._index, self.rows_dropped
                    )
        self._publish_state(now)

    def _poll_toggle(self, now: float) -> bool:
        entry = self.controller.latest()
        if entry is None or now - entry[1] > self.config.controller_timeout_s:
            # Nothing fresh from the producer (headset lost, producer stopped): the next sample only seeds.
            if not self._controller_silent:
                self._controller_silent = True
                self._tracker.reset()
                if self.recording:
                    logger.warning(
                        "Recording %04d continues without the headset relay; it ends with the next toggle or at shutdown",
                        self._index,
                    )
            return False
        self._controller_silent = False
        count = self.controller.count
        if count == self._seen:
            return False
        self._seen = count
        return self._tracker.update(entry[0]) == 1

    def _disk_low(self, now: float) -> bool:
        if now - self._last_disk_check < self.config.disk_check_period_s:
            return False
        self._last_disk_check = now
        return self._disk_free(self.run_directory) < self.config.stop_free_gb * GIB

    def _start(self, now: float) -> None:
        free = self._disk_free(self.run_directory)
        if free < self.config.min_free_gb * GIB:
            self.refused += 1
            logger.error(
                "Recording not started: %.1f GiB free at %s, at least %.1f GiB needed",
                free / GIB,
                self.config.record_root,
                self.config.min_free_gb,
            )
            return
        index = self._index + 1
        directory = self.run_directory / f"{index:04d}"
        streams = self._streams()
        try:
            writer = self._writer_factory(
                directory,
                build_row=self._build_row,
                streams=streams,
                max_queue=self.config.max_queue,
                meta=dict(
                    self._meta,
                    index=index,
                    state_hz=self.config.state_hz,
                    image_max_hz=self.config.image_max_hz,
                    cameras=list(self.selection.active),
                ),
            )
        except OSError as error:
            self.refused += 1
            logger.error("Recording not started: cannot create %s: %s", directory, error)
            return
        self._index = index
        self._writer = writer
        self._last_disk_check = now
        self.topics.arm_cameras()  # only frames received from here on are recorded
        self.started += 1
        if self.topics.snapshot().body is None:
            logger.warning("Recording %04d starts without robot state: no lowstate received yet", index)
        logger.warning(
            "Recording %04d STARTED in %s (cameras %s)",
            index,
            directory,
            format_camera_selection(self.selection.active),
        )

    def _stop(self, reason: str) -> None:
        writer, self._writer = self._writer, None
        self.topics.disarm_cameras()
        writer.request_close(reason)
        self._closing.append((self._index, writer))
        self.stopped += 1
        logger.warning("Recording %04d STOPPED (%s)", self._index, reason)

    def _reap(self) -> None:
        for entry in [entry for entry in self._closing if entry[1].finished]:
            self._closing.remove(entry)
            self._report(*entry)

    @staticmethod
    def _report(index: int, writer: Any) -> None:
        status = writer.status()
        log = logger.error if status["failed"] else logger.info
        log(
            "Recording %04d written: %d rows, %d images, %d rows dropped, %d errors%s",
            index,
            status["rows"],
            status["images"],
            status["rows_dropped"],
            status["errors"],
            f" ({status['error']})" if status["error"] else "",
        )

    def _publish_state(self, now: float, *, force: bool = False) -> None:
        state = (self.recording, self._index if self.recording else -1)
        if not force and state == self._last_state and now - self._last_state_at < self.config.state_period_s:
            return
        self._last_state, self._last_state_at = state, now
        try:
            written = self.publisher.publish(
                RecordingStateSample(recording=state[0], demo_index=state[1], stamp_ns=int(self._wall_ns()))
            )
        except Exception as error:  # noqa: BLE001
            written = False
            if self.states_rejected == 0:
                logger.warning("recording/state publish failed: %s", error)
        if written is False:
            self.states_rejected += 1
        else:
            self.states_published += 1

    def shutdown(self) -> None:
        """Close the open recording, wait for the writers, report 'not recording' to the headset."""

        if self.recording:
            self._stop(END_SHUTDOWN)
        deadline = time.monotonic() + self.config.drain_timeout_s
        for index, writer in self._closing:
            writer.close(max(0.0, deadline - time.monotonic()))
            if not writer.finished:
                logger.error(
                    "Recording %04d: the writer did not finish within %.0f s; its last rows may be missing",
                    index,
                    self.config.drain_timeout_s,
                )
            self._report(index, writer)
        self._closing.clear()
        for _ in range(3):  # best-effort topic: repeat so the headset sees the end
            self._publish_state(self._clock(), force=True)

    def status_line(self) -> str:
        text = f"recording {self._index:04d}" if self.recording else "idle"
        if self.recording:
            status = self._writer.status()
            text += f" (rows {status['rows']}, images {status['images']}, queue {status['queue_size']})"
        return (
            f"{text}; started {self.started}, stopped {self.stopped}, refused {self.refused}, rows dropped {self.rows_dropped}; "
            f"cameras {format_camera_selection(self.selection.active)}; state published {self.states_published}"
        )


__all__ = [
    "END_DISK_LOW",
    "END_OPERATOR",
    "END_SHUTDOWN",
    "END_WRITER_FAILED",
    "RecorderConfig",
    "RecorderSession",
    "free_bytes",
]
