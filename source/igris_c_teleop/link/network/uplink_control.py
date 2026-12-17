"""The PC's side of the 9102 control plane (vr_link 3.2): requests in, catalog / status / results out.

:class:`~.tcp_device.UplinkTcpServer` reads the 9102 connection on its receive thread. For a headset whose ``Hello``
says 3.2 or newer it opens a session here: the requests it reads are queued with the connection's number
(:meth:`UplinkControl.take_requests`), and this module's writer thread sends on the same socket, in this order: the
PC's ``Hello``, the ``ControlCatalog``, then the results and the newest ``ControlStatus``. To an older headset nothing
is ever written: it does not read 9102, and the writes would fill the PC's socket buffer.

Delivery rules (``thirdparty/vr_link/README.md``, "Control plane"):

* catalog: whole; sent again when it changes, before any result or status queued after it;
* status: a level; only the newest unsent one goes out;
* results: events; each goes out once, in order; a result for a connection that has ended is dropped (the headset
  reports its request as failed and does not send it again);
* requests are read whatever the pose stream does (a Stopped headset sends no pose).

The writer is its own thread, so a headset that stops reading never blocks the pose receive path; what waits for it
is bounded by the newest catalog, the newest status and the results of the requests read.
"""

from __future__ import annotations

import logging
import socket
import threading
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field

from ..messages.control import (
    ControlItem,
    ControlItemState,
    ControlRequestInfo,
    ControlResultInfo,
    build_control_catalog_payload,
    build_control_result_payload,
    build_control_status_payload,
)
from ..messages.downlink import build_hello_payload
from ..messages.framing import UPLINK_MAX_PAYLOAD_BYTES, FramingError, frame_payload
from ..utils.clocks import wall_ns as now_wall_ns

logger = logging.getLogger(__name__)

# The headset's Hello must say at least this minor of protocol 3 before the PC writes anything on 9102.
CONTROL_MIN_MINOR = 2
_WAIT_SEC = 0.5
_JOIN_SEC = 2.0


@dataclass(frozen=True)
class ControlRequestEvent:
    """A request read on connection number ``connection``; ``received`` is the local monotonic time."""

    connection: int
    request: ControlRequestInfo
    received: float


@dataclass
class _Session:
    connection: int
    conn: socket.socket
    catalog_due: bool = True
    catalog_sent: bool = False
    status_due: bool = True
    results: deque[ControlResultInfo] = field(default_factory=deque)
    closed: bool = False
    thread: threading.Thread | None = None


class UplinkControl:
    """Requests read on 9102 and the records to send back, shared by the receive thread, the writer and the producer.

    Producer side (any thread, never blocks on the network): :meth:`set_catalog`, :meth:`set_status`,
    :meth:`take_requests`, :meth:`post_result`. Server side: :meth:`open_session`, :meth:`push_request`,
    :meth:`close_session`.
    """

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._catalog: tuple[ControlItem, ...] | None = None
        self._status: tuple[ControlItemState, ...] | None = None
        self._session: _Session | None = None
        self._requests: deque[ControlRequestEvent] = deque()
        self.requests_read = 0
        self.results_sent = 0
        self.results_dropped = 0

    # -- producer side ------------------------------------------------------------------------------------------

    def set_catalog(self, items: Sequence[ControlItem]) -> None:
        """The whole item list; sent to the current 3.2 connection now and to every later one first."""

        with self._cond:
            self._catalog = tuple(items)
            if self._session is not None:
                self._session.catalog_due = True
                self._session.status_due = True
                self._cond.notify_all()

    def set_status(self, states: Sequence[ControlItemState], *, send: bool = True) -> None:
        """The newest state of every item. ``send`` false only stores it: the next connection starts with it, the
        current one keeps what it has (a sender may skip a status whose values did not change)."""

        with self._cond:
            self._status = tuple(states)
            if send and self._session is not None:
                self._session.status_due = True
                self._cond.notify_all()

    def take_requests(self) -> list[ControlRequestEvent]:
        """Every request read since the last call, oldest first; each must be answered with :meth:`post_result`."""

        with self._cond:
            requests = list(self._requests)
            self._requests.clear()
        return requests

    def post_result(self, connection: int, result: ControlResultInfo) -> bool:
        """Queue the answer to a request of ``connection``; False (and dropped) when that connection has ended."""

        with self._cond:
            session = self._session
            if session is None or session.closed or session.connection != connection:
                self.results_dropped += 1
                return False
            session.results.append(result)
            self._cond.notify_all()
            return True

    @property
    def connection(self) -> int | None:
        """Number of the connection the control plane is open on, or None."""

        with self._cond:
            return None if self._session is None else self._session.connection

    # -- server side --------------------------------------------------------------------------------------------

    def open_session(self, conn: socket.socket, connection: int) -> None:
        """Start the writer for ``conn`` (a headset that said 3.2); the PC's Hello is its first record."""

        session = _Session(connection, conn)
        with self._cond:
            if self._session is not None:
                raise RuntimeError("UplinkControl: a session is already open")
            self._session = session
        session.thread = threading.Thread(
            target=self._write, args=(session,), name=f"uplink-control-{connection}", daemon=True
        )
        session.thread.start()

    def push_request(self, connection: int, request: ControlRequestInfo) -> None:
        with self._cond:
            self._requests.append(ControlRequestEvent(connection, request, time.monotonic()))
            self.requests_read += 1

    def close_session(self, connection: int) -> None:
        """End the session of ``connection``: unsent results are dropped. Shut the socket down first, so a writer
        blocked in ``sendall`` returns."""

        with self._cond:
            session = self._session
            if session is None or session.connection != connection:
                return
            session.closed = True
            self._session = None
            self.results_dropped += len(session.results)
            if session.results:
                logger.info(
                    "Control plane: %d result(s) not sent, connection %d ended", len(session.results), connection
                )
            session.results.clear()
            self._cond.notify_all()
        if session.thread is not None:
            session.thread.join(timeout=_JOIN_SEC)

    # -- writer -------------------------------------------------------------------------------------------------

    def _has_work(self, session: _Session) -> bool:
        if session.catalog_due and self._catalog is not None:
            return True
        return session.catalog_sent and (bool(session.results) or (session.status_due and self._status is not None))

    def _write(self, session: _Session) -> None:
        seq = 0
        if not self._send(session, build_hello_payload(seq=seq, wall_ns=now_wall_ns())):
            return
        while True:
            with self._cond:
                while not session.closed and not self._has_work(session):
                    self._cond.wait(timeout=_WAIT_SEC)
                if session.closed:
                    return
                batch: list[tuple[str, object]] = []
                if session.catalog_due and self._catalog is not None:
                    batch.append(("catalog", self._catalog))
                    session.catalog_due = False
                    session.catalog_sent = True
                if session.catalog_sent:
                    while session.results:
                        batch.append(("result", session.results.popleft()))
                    if session.status_due and self._status is not None:
                        batch.append(("status", self._status))
                        session.status_due = False
            for kind, data in batch:
                seq += 1
                try:
                    if kind == "catalog":
                        payload = build_control_catalog_payload(data, seq=seq, wall_ns=now_wall_ns())
                    elif kind == "status":
                        payload = build_control_status_payload(data, seq=seq, wall_ns=now_wall_ns())
                    else:
                        payload = build_control_result_payload(data, seq=seq, wall_ns=now_wall_ns())
                except ValueError as error:
                    # A wrong item or result from the producer: skip that record, keep the connection.
                    logger.error("Control plane: not sending a %s record: %s", kind, error)
                    continue
                if not self._send(session, payload):
                    return
                if kind == "result":
                    with self._cond:
                        self.results_sent += 1

    def _send(self, session: _Session, payload: bytes) -> bool:
        try:
            record = frame_payload(payload, UPLINK_MAX_PAYLOAD_BYTES)
        except FramingError as error:
            logger.error("Control plane: record not sent: %s", error)
            return True
        try:
            session.conn.sendall(record)
        except OSError as error:
            if not session.closed:
                logger.info("Control plane: connection %d ended while sending (%s)", session.connection, error)
            return False
        return True


__all__ = ["CONTROL_MIN_MINOR", "ControlRequestEvent", "UplinkControl"]
