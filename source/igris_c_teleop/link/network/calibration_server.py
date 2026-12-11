"""Calibration request server (port 9101) and the providers that feed it.

Protocol (vr_link protocol 3; Unreal ``ASettingPawn::RequestCalibration``): the
headset connects, sends a framed uplink ``Hello`` and ``CalibrationRequest``
and reads a framed downlink ``Hello`` and ``Calibration`` until the server
closes the connection. One request per connection. A ``Hello`` without a
request, or no parsable record at all within ``request_timeout``, is answered
anyway (logged), so a plain connect also works as a request. A headset of
another protocol version (``Hello`` with another major, a first record that is
not a ``Hello``, protocol 2 framing) gets no reply: the error is logged and the
connection closed.

The payload comes from a *provider*, a zero-argument callable returning the
calibration mapping, evaluated on every request so simulators can answer
with their live camera model. A provider that raises (for example
:class:`LatestValueProvider` before its first ``set``, or a file provider
whose file is missing) is answered with ``Hello`` and a
``CalibrationUnavailable`` carrying the reason (3.1, :func:`unavailable_reason`).
A 3.0 headset ignores that record and reports a failed request, as it did when
the server closed without a reply.
"""

from __future__ import annotations

import logging
import os
import socket
import threading
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Tuple, Union

from ..calibration.schema import CalibrationError, CalibrationNotConfigured, CalibrationNotReady, validate_calibration
from ..messages.calibration import (
    CalibrationUnavailableReason,
    build_calibration_payload,
    build_calibration_unavailable_payload,
    decode_calibration,
    decode_calibration_unavailable,
)
from ..messages.downlink import DownlinkKind, build_hello_payload, decode_hello, parse_downlink
from ..messages.framing import HEADER_SIZE, PROTOCOL_MAJOR, FramingError, ProtocolMismatch, RecordReader, frame_payload
from ..messages.uplink import (
    UplinkKind,
    build_calibration_request_payload,
    build_uplink_hello_payload,
    decode_uplink_hello,
    parse_uplink,
)
from ..utils.clocks import wall_ns

logger = logging.getLogger(__name__)

CalibrationProvider = Callable[[], Mapping[str, Any]]
_ACCEPT_POLL_SEC = 0.5
_RECV_CHUNK = 256
_REQUEST_MAX_BYTES = 4096


# --- providers ------------------------------------------------------------------


def static_provider(cal: Mapping[str, Any]) -> CalibrationProvider:
    """Serve one validated calibration forever."""

    valid = validate_calibration(cal)
    return lambda: valid


class LatestValueProvider:
    """Thread-safe holder filled by the producer thread, read by the server thread.

    Raises :class:`CalibrationNotReady` until :meth:`set` has been called once.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._value: Optional[Dict[str, Any]] = None

    def set(self, cal: Mapping[str, Any]) -> None:
        valid = validate_calibration(cal)
        with self._lock:
            self._value = valid

    def clear(self) -> None:
        with self._lock:
            self._value = None

    @property
    def ready(self) -> bool:
        with self._lock:
            return self._value is not None

    def __call__(self) -> Dict[str, Any]:
        with self._lock:
            if self._value is None:
                raise CalibrationNotReady("calibration not available yet")
            return dict(self._value)


def yaml_file_provider(
    path: Union[str, Path], *, image_width: Optional[int] = None, image_height: Optional[int] = None
) -> CalibrationProvider:
    """Serve a flat calibration YAML, re-reading it when its mtime changes."""

    from ..calibration.yaml_io import load_unreal_yaml

    target = Path(path)
    cache: Dict[str, Any] = {}

    def provider() -> Mapping[str, Any]:
        mtime = os.stat(target).st_mtime_ns
        if cache.get("mtime") != mtime:
            cache["value"] = load_unreal_yaml(target, image_width=image_width, image_height=image_height)
            cache["mtime"] = mtime
        return cache["value"]

    return provider


def json_file_provider(
    path: Union[str, Path], *, image_width: Optional[int] = None, image_height: Optional[int] = None
) -> CalibrationProvider:
    """Serve a ready JSON calibration file, re-reading it when its mtime changes."""

    from ..calibration.yaml_io import calibration_from_json

    target = Path(path)
    cache: Dict[str, Any] = {}

    def provider() -> Mapping[str, Any]:
        mtime = os.stat(target).st_mtime_ns
        if cache.get("mtime") != mtime:
            cache["value"] = calibration_from_json(target, image_width, image_height)
            cache["mtime"] = mtime
        return cache["value"]

    return provider


def not_configured_provider(detail: str) -> CalibrationProvider:
    """Provider for a PC without a calibration source: every request is answered ``NotConfigured``."""

    def provider() -> Mapping[str, Any]:
        raise CalibrationNotConfigured(detail)

    return provider


_DETAIL_MAX_CHARS = 200


def unavailable_reason(error: BaseException) -> Tuple[CalibrationUnavailableReason, str]:
    """``(reason, detail)`` of the ``CalibrationUnavailable`` reply for a provider failure."""

    detail = str(error) or type(error).__name__
    if isinstance(error, CalibrationNotConfigured):
        reason = CalibrationUnavailableReason.NOT_CONFIGURED
    elif isinstance(error, CalibrationNotReady):
        reason = CalibrationUnavailableReason.NOT_READY
    elif isinstance(error, FileNotFoundError):
        reason = CalibrationUnavailableReason.FILE_MISSING
        # The file name only: the reply is shown on the headset, the full path stays in this PC's log.
        detail = f"{Path(str(error.filename)).name if error.filename else 'calibration file'} does not exist"
    elif isinstance(error, (CalibrationError, OSError, KeyError, TypeError, ValueError)) or type(
        error
    ).__module__.startswith("yaml"):
        reason = CalibrationUnavailableReason.FILE_INVALID
    else:
        reason = CalibrationUnavailableReason.UNKNOWN
        detail = type(error).__name__
    return reason, detail[:_DETAIL_MAX_CHARS]


class CalibrationUnavailable(CalibrationError):
    """The server answered a request with ``CalibrationUnavailable`` (client side)."""

    def __init__(self, reason: CalibrationUnavailableReason, detail: str = "") -> None:
        super().__init__(f"the PC has no calibration ({reason.name}){': ' + detail if detail else ''}")
        self.reason = reason
        self.detail = detail


# --- server ---------------------------------------------------------------------


class CalibrationServer:
    """Answers a ``CalibrationRequest`` on ``host:port`` from a daemon thread."""

    def __init__(
        self,
        provider: CalibrationProvider,
        *,
        host: str = "0.0.0.0",
        port: int = 9101,
        request_timeout: float = 2.0,
    ) -> None:
        self._provider = provider
        self._host = host
        self._port = int(port)
        self._request_timeout = float(request_timeout)
        self._server: Optional[socket.socket] = None
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self.served_count = 0
        self.failed_count = 0  # requests without a Calibration (refused, provider failure, send failure)
        self.unavailable_count = 0  # of those, answered with a CalibrationUnavailable

    @property
    def port(self) -> int:
        """Bound port (differs from the requested one only when it was 0)."""

        return self._port

    def start(self) -> None:
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((self._host, self._port))
        server.listen(4)
        server.settimeout(_ACCEPT_POLL_SEC)
        self._port = server.getsockname()[1]
        self._server = server
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="calibration-server", daemon=True)
        self._thread.start()
        logger.info("Calibration server listening on %s:%d", self._host, self._port)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        if self._server is not None:
            self._server.close()
            self._server = None

    def __enter__(self) -> "CalibrationServer":
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()

    # -- internals -------------------------------------------------------------

    def _run(self) -> None:
        assert self._server is not None
        while not self._stop.is_set():
            try:
                conn, addr = self._server.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            try:
                self._serve_one(conn, addr)
            finally:
                conn.close()

    def _serve_one(self, conn: socket.socket, addr) -> None:
        try:
            requested = self._read_request(conn)
        except ProtocolMismatch as error:
            self.failed_count += 1
            logger.error("Calibration: request from %s refused: %s", addr[0], error)
            return
        if not requested:
            logger.warning("Calibration: no CalibrationRequest from %s; responding anyway", addr[0])
        now = wall_ns()
        hello = build_hello_payload(seq=0, wall_ns=now)
        unavailable: Optional[CalibrationUnavailableReason] = None
        try:
            payload = build_calibration_payload(self._provider(), seq=1, wall_ns=now)
        except Exception as error:  # every failure is answered with its reason (3.1)
            unavailable, detail = unavailable_reason(error)
            self.failed_count += 1
            if unavailable is CalibrationUnavailableReason.UNKNOWN:
                logger.exception("Calibration: provider failed for %s", addr[0])
            else:
                logger.warning("Calibration: none for %s (%s): %s", addr[0], unavailable.name, error)
            payload = build_calibration_unavailable_payload(unavailable, detail, seq=1, wall_ns=now)
        record = frame_payload(hello) + frame_payload(payload)
        try:
            conn.sendall(record)
        except OSError as error:
            if unavailable is None:
                self.failed_count += 1
            logger.error("Calibration: send to %s failed: %s", addr[0], error)
            return
        if unavailable is not None:
            self.unavailable_count += 1
            return
        self.served_count += 1
        logger.info("Sent calibration (%d bytes) to %s:%d", len(record), addr[0], addr[1])

    def _read_request(self, conn: socket.socket) -> bool:
        """Read the Hello and the CalibrationRequest (lenient about a missing request).

        True when a CalibrationRequest arrived, False when nothing parsable
        arrived in time or the client stopped after its Hello. Raises
        :class:`ProtocolMismatch` for a client of another protocol version.
        """

        conn.settimeout(self._request_timeout)
        reader = RecordReader(max_payload_bytes=_REQUEST_MAX_BYTES)
        received = 0
        greeted = False
        try:
            while received < _REQUEST_MAX_BYTES:
                chunk = conn.recv(_RECV_CHUNK)
                if not chunk:
                    break
                received += len(chunk)
                records = reader.feed(chunk)
                if reader.legacy_magic is not None:
                    raise ProtocolMismatch(
                        f"protocol 2 record ({reader.legacy_magic}); this side needs protocol {PROTOCOL_MAJOR} "
                        "(update the headset app)"
                    )
                for record in records:
                    packet = parse_uplink(record)
                    if not greeted:
                        if packet.kind is not UplinkKind.HELLO:
                            raise ProtocolMismatch(f"the first record is {packet.kind.name}, not a Hello")
                        decode_uplink_hello(packet).check()
                        greeted = True
                    elif packet.kind is UplinkKind.CALIBRATION_REQUEST:
                        return True
                if reader.framing_errors and reader.pending_bytes < HEADER_SIZE:
                    return False  # garbage (e.g. a text request); do not wait for more
        except socket.timeout:
            pass
        except ProtocolMismatch:
            raise
        except FramingError as error:
            logger.warning("Calibration: unparsable request: %s", error)
        except OSError as error:
            logger.warning("Calibration: request read failed: %s", error)
        return False


def request_calibration(host: str, port: int, *, timeout: float = 5.0) -> Dict[str, Any]:
    """Client side of the protocol (tests, diagnostics): returns the decoded calibration mapping.

    Raises :class:`ProtocolMismatch` when the server's Hello carries another protocol version.
    """

    with socket.create_connection((host, port), timeout=timeout) as conn:
        conn.sendall(
            frame_payload(build_uplink_hello_payload(seq=0)) + frame_payload(build_calibration_request_payload(seq=1))
        )
        reader = RecordReader()
        greeted = False
        while True:
            chunk = conn.recv(65536)
            if not chunk:
                break
            for record in reader.feed(chunk):
                packet = parse_downlink(record)
                if not greeted:
                    decode_hello(packet).check()
                    greeted = True
                elif packet.kind is DownlinkKind.CALIBRATION:
                    return decode_calibration(packet)
                elif packet.kind is DownlinkKind.CALIBRATION_UNAVAILABLE:
                    raise CalibrationUnavailable(*decode_calibration_unavailable(packet))
    raise CalibrationError("calibration server closed the connection without a reply")


__all__ = [
    "CalibrationProvider",
    "CalibrationServer",
    "CalibrationUnavailable",
    "LatestValueProvider",
    "json_file_provider",
    "not_configured_provider",
    "request_calibration",
    "static_provider",
    "unavailable_reason",
    "yaml_file_provider",
]
