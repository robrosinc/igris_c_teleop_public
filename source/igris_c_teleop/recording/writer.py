"""Files of one recording, written on a background thread.

    <directory>/
      segment.json        selected camera streams, start and end, end reason, counts
      state.jsonl         one row per recorder tick (the ``build_row`` the caller gives)
      images.jsonl        one line per stored camera frame
      camera_info.jsonl   one line per distinct calibration
      <stream>/<capture stamp ns>.jpg   the frame exactly as the robot sent it

``state.jsonl`` and ``camera_info.jsonl`` follow hit-execution's recorder. Camera frames are not
decoded or encoded again: a stream with two cameras in one image stays one image, and ``images.jsonl``
names the cameras it holds. The caller never blocks: rows wait in a bounded queue and are dropped,
counted, when it is full.
"""

from __future__ import annotations

import errno
import hashlib
import json
import logging
import math
import os
import queue
import struct
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger("igris_c_teleop.recording")

RECORDING_FORMAT = "igris_c_teleop.recording.v1"
SEGMENT_FILE = "segment.json"
DEFAULT_MAX_QUEUE = 512
# Disk errors that end the recording at once; any other image error only skips that frame.
FATAL_ERRNOS = (errno.ENOSPC, errno.EROFS, errno.EIO, errno.EDQUOT)
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
JPEG_MAGIC = b"\xff\xd8"


def image_extension(encoding: str, data: bytes) -> str | None:
    """File extension of a frame from the sender's format text, else from the first bytes."""

    text = encoding.strip().lower()
    if "jpeg" in text or "jpg" in text:
        return "jpg"
    if "png" in text:
        return "png"
    if data[:2] == JPEG_MAGIC:
        return "jpg"
    if data[:8] == PNG_MAGIC:
        return "png"
    return None


def image_size(data: bytes) -> tuple[int, int] | None:
    """(width, height) read from a JPEG or PNG header, without decoding the image."""

    if data[:8] == PNG_MAGIC:
        return struct.unpack(">II", data[16:24]) if len(data) >= 24 else None
    if data[:2] != JPEG_MAGIC:
        return None
    offset = 2
    while offset + 4 <= len(data):
        if data[offset] != 0xFF:
            return None
        marker = data[offset + 1]
        if marker == 0xFF:  # fill byte before a marker
            offset += 1
            continue
        if marker == 0x01 or 0xD0 <= marker <= 0xD8:  # markers without a length
            offset += 2
            continue
        if marker == 0xD9:
            return None
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):  # start of frame
            if offset + 9 > len(data):
                return None
            height, width = struct.unpack(">HH", data[offset + 5 : offset + 9])
            return width, height
        offset += 2 + struct.unpack(">H", data[offset + 2 : offset + 4])[0]
    return None


def json_safe(value: Any) -> Any:
    """JSON-ready copy: NaN and infinity become None, arrays become lists, unknown objects their repr."""

    if isinstance(value, np.ndarray):
        if value.dtype.kind == "f" and np.isfinite(value).all():
            return value.tolist()
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [json_safe(item) for item in value]
    return repr(value)


def _line(stream, value: Any) -> None:
    stream.write(json.dumps(json_safe(value), allow_nan=False, separators=(",", ":")) + "\n")
    stream.flush()


class SegmentWriter:
    """Writes one recording. ``record`` never blocks; ``request_close`` lets the thread finish the queue.

    ``build_row(snapshot, record_index=, record_epoch_ns=, monotonic_s=)`` makes the ``state.jsonl`` row of
    one tick (the robot's row format: ``robot.recording.rows.build_state_row``). ``streams`` are the
    selected :class:`~.cameras.CameraStream` entries; the frames passed to ``record`` carry ``value``
    (``stream``, ``stamp_ns``, ``encoding``, ``frame_id``, ``data``) and ``received_at``, the
    calibrations ``value`` (``width``, ``height``, ``K``, ``D``, ``distortion_model``, ``stamp_ns``,
    ``frame_id``).
    """

    def __init__(
        self,
        directory: Path,
        *,
        build_row: Callable[..., dict[str, Any]],
        streams: Sequence[Any] = (),
        meta: Mapping[str, Any] | None = None,
        max_queue: int = DEFAULT_MAX_QUEUE,
        wall_ns: Callable[[], int] = time.time_ns,
    ) -> None:
        if max_queue < 1:
            raise ValueError("max_queue must be positive")
        self.directory = Path(directory)
        self._build_row = build_row
        self._streams = {stream.name: stream for stream in streams}
        self._wall_ns = wall_ns
        self._queue: queue.Queue = queue.Queue(maxsize=int(max_queue))
        self._closing = threading.Event()
        self._reason = ""
        self._serial = 0
        self.rows = 0
        self.images = 0
        self.rows_dropped = 0
        self.duplicates = 0
        self.errors = 0
        self.error = ""
        self.failed = False
        self._info_ids: set[str] = set()
        self._warned: set[str] = set()
        # The folder and the files are created here, on the caller's thread: a disk problem shows at the start.
        self.directory.mkdir(parents=True, exist_ok=False)
        for name in self._streams:
            (self.directory / name).mkdir()
        self._meta: dict[str, Any] = dict(
            format=RECORDING_FORMAT,
            **dict(meta or {}),
            started_epoch_ns=int(self._wall_ns()),
            ended_epoch_ns=None,
            closed=False,  # stays false when the recorder was killed before it could close the recording
            end_reason=None,
            streams={
                name: dict(
                    topic=stream.topic,
                    cameras=list(stream.cameras),
                    layout="side_by_side" if len(stream.cameras) > 1 else "single",
                    encoding=None,
                    width=None,
                    height=None,
                    frames=0,
                )
                for name, stream in self._streams.items()
            },
            counts=self._counts(),
        )
        self._write_meta()
        self._state = (self.directory / "state.jsonl").open("x", encoding="utf-8")
        self._index = (self.directory / "images.jsonl").open("x", encoding="utf-8")
        self._calibrations = (self.directory / "camera_info.jsonl").open("x", encoding="utf-8")
        self._thread = threading.Thread(target=self._run, name="igris_c_teleop-recording", daemon=True)
        self._thread.start()

    @property
    def finished(self) -> bool:
        return not self._thread.is_alive()

    def record(
        self,
        snapshot: Any,
        frames: Sequence[Any] = (),
        camera_info: Mapping[str, Any] | None = None,
        *,
        now: float,
    ) -> bool:
        """Queue one row with the camera frames that arrived since the last one; False when it was dropped."""

        if self._closing.is_set() or self.failed:
            self.rows_dropped += 1
            return False
        self._serial += 1  # a dropped row leaves a gap in record_index
        row = self._build_row(snapshot, record_index=self._serial, record_epoch_ns=self._wall_ns(), monotonic_s=now)
        try:
            self._queue.put_nowait((row, tuple(frames), dict(camera_info or {})))
        except queue.Full:
            self.rows_dropped += 1
            return False
        return True

    def request_close(self, reason: str = "") -> None:
        """Stop accepting rows; the thread writes what is queued and closes the files."""

        if not self._closing.is_set():
            self._reason = str(reason)
            self._closing.set()

    def close(self, timeout: float = 2.0, reason: str = "") -> dict[str, Any]:
        self.request_close(reason)
        self._thread.join(timeout)
        return self.status()

    def status(self) -> dict[str, Any]:
        return dict(
            directory=str(self.directory),
            **self._counts(),
            error=self.error,
            failed=self.failed,
            finished=self.finished,
            queue_size=self._queue.qsize(),
        )

    def _counts(self) -> dict[str, int]:
        return dict(
            rows=self.rows,
            images=self.images,
            rows_dropped=self.rows_dropped,
            duplicate_frames=self.duplicates,
            errors=self.errors,
        )

    def _write_meta(self) -> None:
        temporary = self.directory / (SEGMENT_FILE + ".tmp")
        temporary.write_text(json.dumps(json_safe(self._meta), allow_nan=False, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, self.directory / SEGMENT_FILE)

    def _fail(self, error: BaseException) -> None:
        self.failed = True
        self.errors += 1
        self.error = f"{type(error).__name__}: {error}"
        logger.error("Recording %s failed: %s", self.directory, self.error)

    def _skip(self, key: str, message: str) -> None:
        self.errors += 1
        self.error = message
        if key not in self._warned:  # once per recording and kind
            self._warned.add(key)
            logger.warning("Recording %s: %s", self.directory.name, message)

    def _run(self) -> None:
        try:
            while not self.failed:
                try:
                    item = self._queue.get(timeout=0.05)
                except queue.Empty:
                    if self._closing.is_set():
                        break
                    continue
                self._write(*item)
        except Exception as error:  # noqa: BLE001
            self._fail(error)
        finally:
            while True:  # after a failure the queued rows are lost
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    break
                self.rows_dropped += 1
            self._finish()

    def _write(self, row: dict[str, Any], frames: tuple, infos: dict) -> None:
        try:
            _line(self._state, row)
        except OSError as error:
            self._fail(error)
            return
        self.rows += 1
        for sample in frames:
            if self.failed:
                return
            self._write_frame(row["record_index"], sample, infos)

    def _write_frame(self, record_index: int, sample: Any, infos: dict) -> None:
        frame = sample.value
        stream = self._streams.get(frame.stream)
        if stream is None:
            self._skip(f"stream:{frame.stream}", f"frame of {frame.stream}, which this recording did not select")
            return
        extension = image_extension(frame.encoding, frame.data)
        if extension is None:
            self._skip(
                f"format:{frame.stream}", f"{frame.stream}: unknown image format {frame.encoding!r}, frames not stored"
            )
            return
        relative = Path(frame.stream) / f"{frame.stamp_ns}.{extension}"
        try:
            with (self.directory / relative).open("xb") as output:
                output.write(frame.data)
        except FileExistsError:
            self.duplicates += 1
            return
        except OSError as error:
            if error.errno in FATAL_ERRNOS:
                self._fail(error)
            else:
                self._skip(f"write:{frame.stream}", f"{frame.stream}: frame not stored: {error}")
            return
        described = self._meta["streams"][frame.stream]
        if described["frames"] == 0:
            size = image_size(frame.data)
            described.update(
                encoding=frame.encoding,
                width=None if size is None else size[0],
                height=None if size is None else size[1],
            )
            expected = getattr(stream, "expected_size", None)
            if expected is not None and size is not None and tuple(size) != tuple(expected):
                logger.warning(
                    "Recording %s: %s frames are %dx%d, expected %dx%d",
                    self.directory.name,
                    frame.stream,
                    *size,
                    *expected,
                )
        described["frames"] += 1
        try:
            references = {camera: self._save_info(camera, infos.get(camera)) for camera in stream.cameras}
            _line(
                self._index,
                dict(
                    record_index=record_index,
                    path=relative.as_posix(),
                    capture_stamp_ns=frame.stamp_ns,
                    source_stream=frame.stream,
                    source_encoding=frame.encoding,
                    source_frame_id=frame.frame_id,
                    source_received_monotonic_s=sample.received_at,
                    cameras=list(stream.cameras),
                    camera_info_refs=references,
                ),
            )
        except OSError as error:
            self._fail(error)
            return
        self.images += 1

    def _save_info(self, camera: str, sample: Any) -> str | None:
        """Write a calibration once and return its id; the id is hit-execution's hash of the same fields."""

        if sample is None:
            return None
        info = sample.value
        identity = dict(
            width=int(info.width),
            height=int(info.height),
            K=info.K,
            D=info.D,
            distortion_model=str(info.distortion_model),
            frame_id=str(info.frame_id),
            camera=camera,
        )
        key = hashlib.sha256(
            json.dumps(json_safe(identity), sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()[:24]
        if key not in self._info_ids:
            _line(self._calibrations, dict(id=key, **identity, first_capture_stamp_ns=int(info.stamp_ns)))
            self._info_ids.add(key)
        return key

    def _finish(self) -> None:
        for stream in (self._state, self._index, self._calibrations):
            try:
                stream.close()
            except OSError as error:
                self._fail(error)
        self._meta.update(
            ended_epoch_ns=int(self._wall_ns()),
            closed=True,
            end_reason=self._reason or ("writer_failed" if self.failed else ""),
            counts=self._counts(),
            error=self.error,
        )
        try:
            self._write_meta()
        except OSError as error:
            self._fail(error)


__all__ = [
    "DEFAULT_MAX_QUEUE",
    "RECORDING_FORMAT",
    "SEGMENT_FILE",
    "SegmentWriter",
    "image_extension",
    "image_size",
    "json_safe",
]
