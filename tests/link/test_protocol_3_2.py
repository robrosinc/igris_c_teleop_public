"""vr_link 3.2 additions: the control plane on the uplink connection (9102).

Message round trips, and the uplink server's behaviour on a loopback socket: nothing is written to a 3.1 headset or
without a control object; a 3.2 headset gets Hello -> catalog -> status, one result per request, the newest status
only; requests are read without any pose record.
"""

from __future__ import annotations

import socket
import threading
import time

import igris_c_teleop.link.network.tcp_device as tcp
import pytest
from igris_c_teleop.link import types
from igris_c_teleop.link.messages import (
    UPLINK_MAX_PAYLOAD_BYTES,
    ControlHud,
    ControlItem,
    ControlItemState,
    ControlKind,
    ControlOutcome,
    ControlPage,
    ControlRequestInfo,
    ControlResultInfo,
    ControlTone,
    DownlinkKind,
    FramingError,
    RecordReader,
    UplinkKind,
    build_control_catalog_payload,
    build_control_request_payload,
    build_control_result_payload,
    build_control_status_payload,
    build_uplink_hello_payload,
    decode_control_catalog,
    decode_control_request,
    decode_control_result,
    decode_control_status,
    decode_hello,
    frame_payload,
    framing,
    parse_downlink,
    parse_uplink,
)
from igris_c_teleop.link.network.uplink_control import UplinkControl

MIDDOT = "·"

ITEMS = (
    ControlItem("robot.mode", ControlKind.READOUT, "MODE", section="ROBOT STATUS", hud=ControlHud.ALWAYS),
    ControlItem(
        "robot.mode.hold",
        ControlKind.COMMAND,
        "HOLD",
        section="CONTROL MODE",
        description="Holds every joint at its current position.",
        notice="A standing robot can fall.",
        caution=True,
    ),
    ControlItem("robot.mode.low", ControlKind.COMMAND, "LOW", after_resume=True),
    ControlItem(
        "teleop.walk.max_linear",
        ControlKind.NUMBER,
        "WALK SPEED",
        page=ControlPage.SETTINGS,
        section=f"TELEOP {MIDDOT} PC",
        min_value=0.25,
        max_value=1.0,
        step=0.05,
        decimals=2,
        unit="m/s",
    ),
    ControlItem("x.toggle", ControlKind.TOGGLE, "TOGGLE", page=ControlPage.SETTINGS),
    ControlItem("x.choice", ControlKind.CHOICE, "PICK", page=ControlPage.SETTINGS, choices=("A", "B", "C")),
)
STATES = (
    ControlItemState("robot.mode", valid=True, age_ms=12, text="WALK LOW"),
    ControlItemState("robot.estop", valid=True, age_ms=40, text="PRESSED", tone=ControlTone.ALARM),
    ControlItemState("robot.mode.walk", available=False, reason="robot in STOP: HOME first"),
    ControlItemState("teleop.walk.max_linear", valid=True, number=0.5),
    ControlItemState("x.toggle", valid=True, flag=True, tone=ControlTone.CAUTION),
    ControlItemState("x.choice", valid=True, choice=2),
)


# --- messages ---------------------------------------------------------------------------------------------------


def test_catalog_round_trip():
    packet = parse_downlink(build_control_catalog_payload(ITEMS, seq=3, wall_ns=1234))
    assert (packet.kind, packet.seq, packet.wall_ns, packet.sim_ns) == (DownlinkKind.CONTROL_CATALOG, 3, 1234, 0)
    assert decode_control_catalog(packet) == ITEMS


def test_status_round_trip():
    packet = parse_downlink(build_control_status_payload(STATES, seq=4, wall_ns=99))
    assert packet.kind is DownlinkKind.CONTROL_STATUS
    assert decode_control_status(packet) == STATES


@pytest.mark.parametrize(
    "result",
    [
        ControlResultInfo(1, "robot.mode.hold", ControlOutcome.ACCEPTED),
        ControlResultInfo(2**32 - 1, "robot.mode.walk", ControlOutcome.REJECTED, code=-(2**31), detail="already"),
        ControlResultInfo(7, "x", ControlOutcome.BUSY, code=5, detail=f"busy {MIDDOT} hold"),
    ],
)
def test_result_round_trip(result):
    packet = parse_downlink(build_control_result_payload(result, seq=5, wall_ns=1))
    assert packet.kind is DownlinkKind.CONTROL_RESULT
    assert decode_control_result(packet) == result


@pytest.mark.parametrize(
    "request_",
    [
        ControlRequestInfo(1, "robot.mode.hold", types.TeleopState.PAUSED),
        ControlRequestInfo(2**32 - 1, "teleop.walk.max_linear", types.TeleopState.STOPPED, number=0.75),
        ControlRequestInfo(9, "x.toggle", types.TeleopState.ACTIVE, flag=True, choice=-3),
    ],
)
def test_request_round_trip(request_):
    packet = parse_uplink(build_control_request_payload(request_, seq=11, time_ns=2**63))
    assert packet.kind is UplinkKind.CONTROL_REQUEST
    decoded = decode_control_request(packet)
    assert decoded == ControlRequestInfo(
        request_.request_id,
        request_.item,
        request_.teleop_state,
        request_.number,
        request_.flag,
        request_.choice,
        seq=11,
        time_ns=2**63,
    )


def test_request_id_0_is_refused():
    packet = parse_uplink(build_control_request_payload(ControlRequestInfo(0, "x"), seq=1))
    with pytest.raises(FramingError):
        decode_control_request(packet)


def test_builders_refuse_bad_items():
    with pytest.raises(ValueError, match="not unique"):
        build_control_catalog_payload(ITEMS + ITEMS[:1], seq=0, wall_ns=0)
    with pytest.raises(ValueError, match="decimals"):
        build_control_catalog_payload([ControlItem("a", ControlKind.NUMBER, "A", decimals=300)], seq=0, wall_ns=0)
    with pytest.raises(ValueError, match="not finite"):
        build_control_catalog_payload(
            [ControlItem("a", ControlKind.NUMBER, "A", max_value=float("nan"))], seq=0, wall_ns=0
        )
    with pytest.raises(ValueError, match="int32"):
        build_control_result_payload(ControlResultInfo(1, "a", ControlOutcome.FAILED, code=2**31), seq=0, wall_ns=0)


def test_age_is_clamped_to_u32():
    states = (ControlItemState("a", age_ms=2**40), ControlItemState("b", age_ms=-5))
    decoded = decode_control_status(parse_downlink(build_control_status_payload(states, seq=0, wall_ns=0)))
    assert [state.age_ms for state in decoded] == [2**32 - 1, 0]


# --- the uplink server ------------------------------------------------------------------------------------------


def _hello(minor: int, monkeypatch) -> bytes:
    monkeypatch.setattr(framing, "PROTOCOL_MINOR", minor)
    hello = frame_payload(build_uplink_hello_payload(seq=0))
    monkeypatch.undo()
    return hello


def _request(request_id: int, item: str = "robot.mode", seq: int = 1) -> bytes:
    return frame_payload(build_control_request_payload(ControlRequestInfo(request_id, item), seq=seq))


def _read_records(conn: socket.socket, count: int, timeout: float = 3.0) -> list:
    """The next ``count`` downlink packets on ``conn`` (fewer when ``timeout`` passes)."""

    reader = RecordReader(max_payload_bytes=UPLINK_MAX_PAYLOAD_BYTES)
    packets: list = []
    deadline = time.monotonic() + timeout
    conn.settimeout(0.05)
    while len(packets) < count and time.monotonic() < deadline:
        try:
            chunk = conn.recv(65536)
        except TimeoutError:
            continue
        if not chunk:
            break
        packets.extend(parse_downlink(payload) for payload in reader.feed(chunk))
    return packets


def _wait(predicate, timeout: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


class _Server:
    def __init__(self, control: UplinkControl | None) -> None:
        self.device = tcp.UplinkTcpServer(host="127.0.0.1", port=0, control=control)
        self.device.start()
        self.port = self.device._server_socket.getsockname()[1]

    def connect(self) -> socket.socket:
        return socket.create_connection(("127.0.0.1", self.port), timeout=5.0)

    def close(self) -> None:
        self.device.close()


@pytest.fixture
def control():
    link = UplinkControl()
    link.set_catalog(ITEMS[:2])
    link.set_status(STATES[:1])
    return link


def test_a_3_1_headset_gets_nothing_on_9102(control, monkeypatch):
    server = _Server(control)
    try:
        with server.connect() as conn:
            conn.sendall(_hello(1, monkeypatch) + _request(5))
            assert _read_records(conn, 1, timeout=0.6) == []
            # A request on a 3.1 connection is not read.
            assert control.take_requests() == []
            assert control.connection is None
    finally:
        server.close()


def test_without_a_control_object_a_3_2_headset_gets_nothing(monkeypatch):
    server = _Server(None)
    try:
        with server.connect() as conn:
            conn.sendall(_hello(2, monkeypatch))
            assert _read_records(conn, 1, timeout=0.6) == []
    finally:
        server.close()


def test_a_3_2_headset_gets_hello_catalog_status_then_one_result_per_request(control, monkeypatch):
    server = _Server(control)
    try:
        with server.connect() as conn:
            conn.sendall(_hello(2, monkeypatch))
            hello, catalog, status = _read_records(conn, 3)
            assert [hello.kind, catalog.kind, status.kind] == [
                DownlinkKind.HELLO,
                DownlinkKind.CONTROL_CATALOG,
                DownlinkKind.CONTROL_STATUS,
            ]
            assert [hello.seq, catalog.seq, status.seq] == [0, 1, 2]
            assert (decode_hello(hello).protocol_major, decode_hello(hello).protocol_minor) == (3, 2)
            assert decode_control_catalog(catalog) == ITEMS[:2]
            assert decode_control_status(status) == STATES[:1]

            # No pose record at all (a Stopped headset): the requests are read anyway.
            conn.sendall(_request(7, "robot.mode", seq=1) + _request(8, "nope", seq=2))
            assert _wait(lambda: control.requests_read == 2)
            events = control.take_requests()
            assert [(e.request.request_id, e.request.item) for e in events] == [(7, "robot.mode"), (8, "nope")]
            assert {e.connection for e in events} == {control.connection}
            assert not server.device.advance(0.0).connected

            for event in events:
                outcome = ControlOutcome.REJECTED if event.request.item == "nope" else ControlOutcome.ACCEPTED
                assert control.post_result(
                    event.connection, ControlResultInfo(event.request.request_id, event.request.item, outcome)
                )
            results = _read_records(conn, 2)
            assert [decode_control_result(r) for r in results] == [
                ControlResultInfo(7, "robot.mode", ControlOutcome.ACCEPTED),
                ControlResultInfo(8, "nope", ControlOutcome.REJECTED),
            ]
            assert [r.seq for r in results] == [3, 4]

            # A new status goes out; a stored-only one does not.
            control.set_status(STATES[1:2], send=False)
            assert _read_records(conn, 1, timeout=0.4) == []
            control.set_status(STATES[1:3])
            (status,) = _read_records(conn, 1)
            assert decode_control_status(status) == STATES[1:3]

            # A changed catalog is sent whole, followed by the status.
            control.set_catalog(ITEMS)
            catalog, status = _read_records(conn, 2)
            assert decode_control_catalog(catalog) == ITEMS
            assert decode_control_status(status) == STATES[1:3]
    finally:
        server.close()


def test_results_of_an_ended_connection_are_dropped_and_a_new_one_starts_over(control, monkeypatch):
    server = _Server(control)
    try:
        with server.connect() as conn:
            conn.sendall(_hello(2, monkeypatch))
            assert len(_read_records(conn, 3)) == 3
            first = control.connection
        assert _wait(lambda: control.connection is None)
        assert not control.post_result(first, ControlResultInfo(1, "robot.mode", ControlOutcome.ACCEPTED))
        assert control.results_dropped == 1

        with server.connect() as conn:
            conn.sendall(_hello(2, monkeypatch))
            hello, catalog, status = _read_records(conn, 3)
            assert (hello.seq, catalog.kind, status.kind) == (
                0,
                DownlinkKind.CONTROL_CATALOG,
                DownlinkKind.CONTROL_STATUS,
            )
            assert control.connection == first + 1
    finally:
        server.close()


def test_status_is_newest_only_and_results_are_kept_in_order():
    control = UplinkControl()
    pc, headset = socket.socketpair()
    try:
        control.open_session(pc, 1)
        # The writer sends its Hello, then waits for a catalog: everything queued meanwhile goes out in one batch.
        for index in range(50):
            control.set_status([ControlItemState("robot.mode", valid=True, text=f"S{index}")])
        for request_id in range(1, 6):
            assert control.post_result(1, ControlResultInfo(request_id, "robot.mode", ControlOutcome.REJECTED))
        control.set_catalog(ITEMS[:1])
        packets = _read_records(headset, 8, timeout=2.0)
        assert [p.kind for p in packets] == [
            DownlinkKind.HELLO,
            DownlinkKind.CONTROL_CATALOG,
            *[DownlinkKind.CONTROL_RESULT] * 5,
            DownlinkKind.CONTROL_STATUS,
        ]
        assert [decode_control_result(p).request_id for p in packets[2:7]] == [1, 2, 3, 4, 5]
        assert decode_control_status(packets[7])[0].text == "S49"
        assert _read_records(headset, 1, timeout=0.3) == []
        assert control.results_sent == 5
    finally:
        pc.shutdown(socket.SHUT_RDWR)
        control.close_session(1)
        pc.close()
        headset.close()


def test_closing_drops_unsent_results_and_wakes_a_blocked_writer():
    control = UplinkControl()
    pc, headset = socket.socketpair()
    pc.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
    try:
        control.open_session(pc, 3)
        # A catalog far larger than the socket buffers: the writer blocks in sendall, nobody reads.
        big = [ControlItem(f"item.{index}", ControlKind.READOUT, "X" * 200) for index in range(150)]
        control.set_catalog(big)
        time.sleep(0.2)
        control.post_result(3, ControlResultInfo(1, "item.0", ControlOutcome.REJECTED))
        pc.shutdown(socket.SHUT_RDWR)
        closer = threading.Thread(target=control.close_session, args=(3,))
        closer.start()
        closer.join(timeout=3.0)
        assert not closer.is_alive()
        assert control.connection is None
        assert control.results_dropped == 1
    finally:
        pc.close()
        headset.close()
