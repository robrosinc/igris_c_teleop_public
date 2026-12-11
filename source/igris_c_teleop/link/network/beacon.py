"""Discovery beacon (vr_link 3.1): announces this PC side on the LAN by UDP broadcast.

Every ``period_s`` one framed downlink ``Packet`` with a ``Beacon`` body
(:mod:`..messages.beacon`) goes to port 9103 of the broadcast address of every
IPv4 interface that is up, broadcast capable and not the loopback (or of the
interfaces named in ``interfaces``). The headset lists the senders it hears and
takes the address from the datagram, so the operator does not type an IP.

The interfaces are enumerated on every send with ioctls (Linux only), so an
interface that comes up later (Wi-Fi) is picked up. Sending never raises: a
failing address is logged at most once per ``_ERROR_LOG_INTERVAL_SEC``.
"""

from __future__ import annotations

import fcntl
import logging
import socket
import struct
import threading
import time
from typing import Iterable, List, Optional, Sequence, Tuple

from ..messages.beacon import DEFAULT_BEACON_PORT, BeaconInfo, build_beacon_payload
from ..messages.framing import frame_payload
from ..utils.clocks import wall_ns

logger = logging.getLogger(__name__)

# linux/sockios.h, linux/if.h
_SIOCGIFFLAGS = 0x8913
_SIOCGIFBRDADDR = 0x8919
_IFF_UP = 0x1
_IFF_BROADCAST = 0x2
_IFF_LOOPBACK = 0x8
_IFF_RUNNING = 0x40  # carrier present
_USABLE = _IFF_UP | _IFF_BROADCAST | _IFF_RUNNING
_IFREQ_SIZE = 40  # struct ifreq on 64-bit Linux
_ERROR_LOG_INTERVAL_SEC = 10.0


def broadcast_addresses(interfaces: Sequence[str] = ()) -> List[Tuple[str, str]]:
    """``(interface, IPv4 broadcast address)`` of every usable interface, or only of those named in ``interfaces``.

    Usable = up with a carrier, broadcast capable, not the loopback, with an
    IPv4 address. An interface without one (or a name that does not exist) is
    left out. Virtual bridges (docker) count like any other interface; name the
    interfaces to leave them out.
    """

    wanted = {str(name) for name in interfaces}
    found: List[Tuple[str, str]] = []
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        for _, name in socket.if_nameindex():
            if wanted and name not in wanted:
                continue
            request = struct.pack(f"{_IFREQ_SIZE}s", name.encode()[:15])
            try:
                flags = struct.unpack_from("H", fcntl.ioctl(probe.fileno(), _SIOCGIFFLAGS, request), 16)[0]
                if flags & _USABLE != _USABLE or flags & _IFF_LOOPBACK:
                    continue
                reply = fcntl.ioctl(probe.fileno(), _SIOCGIFBRDADDR, request)
            except OSError:
                continue  # no IPv4 address on this interface
            found.append((name, socket.inet_ntoa(reply[20:24])))
    return found


class BeaconSender:
    """Broadcasts ``info`` every ``period_s`` from a daemon thread until :meth:`stop`."""

    def __init__(
        self,
        info: BeaconInfo,
        *,
        port: int = DEFAULT_BEACON_PORT,
        period_s: float = 1.0,
        interfaces: Iterable[str] = (),
        addresses: Optional[Sequence[str]] = None,
    ) -> None:
        if period_s <= 0.0:
            raise ValueError(f"beacon period must be positive, got {period_s}")
        self.info = info
        self.port = int(port)
        self.period_s = float(period_s)
        self.interfaces = tuple(str(name) for name in interfaces)
        # Fixed destination addresses instead of the interfaces' broadcast addresses (tests).
        self._addresses = None if addresses is None else tuple(addresses)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._socket: Optional[socket.socket] = None
        self._sequence = 0
        self._last_error_log: dict[str, float] = {}
        self._last_targets: Tuple[str, ...] = ()
        self.sent = 0

    def start(self) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        self._socket = sock
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="discovery-beacon", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        if self._socket is not None:
            self._socket.close()
            self._socket = None

    def __enter__(self) -> "BeaconSender":
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()

    def _targets(self) -> Tuple[str, ...]:
        if self._addresses is not None:
            return self._addresses
        try:
            return tuple(address for _, address in broadcast_addresses(self.interfaces))
        except OSError as error:
            self._log_error("interfaces", error)
            return ()

    def _log_error(self, key: str, error: Exception) -> None:
        now = time.monotonic()
        if now - self._last_error_log.get(key, -_ERROR_LOG_INTERVAL_SEC) >= _ERROR_LOG_INTERVAL_SEC:
            self._last_error_log[key] = now
            logger.warning("Discovery beacon (%s): %s", key, error)

    def send_once(self) -> int:
        """Send one beacon to every target; returns how many datagrams went out."""

        if self._socket is None:
            return 0
        targets = self._targets()
        if targets != self._last_targets:
            self._last_targets = targets
            logger.info(
                "Discovery beacon %r (%s) every %.1f s to UDP %d of %s",
                self.info.name,
                self.info.source.name.lower(),
                self.period_s,
                self.port,
                ", ".join(targets) if targets else "no interface (none is up with an IPv4 broadcast address)",
            )
        if not targets:
            return 0
        datagram = frame_payload(build_beacon_payload(self.info, seq=self._sequence, wall_ns=wall_ns()))
        self._sequence = (self._sequence + 1) & 0xFFFFFFFF
        delivered = 0
        for address in targets:
            try:
                self._socket.sendto(datagram, (address, self.port))
                delivered += 1
            except OSError as error:
                self._log_error(address, error)
        self.sent += delivered
        return delivered

    def _run(self) -> None:
        while not self._stop.is_set():
            self.send_once()
            self._stop.wait(self.period_s)


__all__ = ["BeaconSender", "broadcast_addresses"]
