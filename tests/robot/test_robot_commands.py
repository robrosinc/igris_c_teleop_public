"""Robot commands of the control plane: items, the PC's rules, the service slots and the answers (fake SDK client)."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest
from igris_c_teleop.app.producer.cli import parse_args
from igris_c_teleop.control.registry import ControlRegistry, Deferred
from igris_c_teleop.link.messages import ControlKind, ControlOutcome, ControlPage, ControlRequestInfo
from igris_c_teleop.link.types import TeleopState
from igris_c_teleop.robot.commands import (
    COMMANDS,
    ITEM_HAND_INIT,
    ITEM_HOLD,
    ITEM_HOME,
    ITEM_LOW,
    ITEM_SIM_RESET,
    ITEM_WALK,
    ITEM_WALK_LOW,
    REASON_HOME_FIRST,
    answer_result,
    command_states_from_sdk,
    robot_command_entries,
)
from igris_c_teleop.robot.dds.control_mode import ControlModeClient, ServiceAnswer, call_service

# igris_c_sdk v2.1.1 wheel values.
SDK = SimpleNamespace(
    CONTROL_MODE_CMD_MOTION_PRESET=0,
    CONTROL_MODE_CMD_JOINT_POSITION_HOLD=2,
    CONTROL_MODE_CMD_WALKMODE_ON=4,
    CONTROL_MODE_CMD_LOW_LEVEL_JOINT_CONTROL=5,
    CONTROL_MODE_CMD_LOW_LEVEL_WALKMODE_ON=6,
    MUJOCO_SIM_RESET=3,
    ROBOT_STATE_NOT_READY=0,
    ROBOT_STATE_IDLE=1,
    ROBOT_STATE_STOP=2,
    ROBOT_STATE_LOW=3,
    ROBOT_STATE_WALK_LOW=6,
    ROBOT_STATE_WALK=10,
)
STATES = command_states_from_sdk(SDK)
ALL_IDS = [ITEM_HOLD, ITEM_HOME, ITEM_WALK, ITEM_LOW, ITEM_WALK_LOW, ITEM_HAND_INIT]
WAIT_S = 2.0
# Fake client call names: "mode<ControlModeCommandType value>".
HOLD_CALL, HOME_CALL, WALK_CALL, LOW_CALL, WALK_LOW_CALL = "mode2", "mode0", "mode4", "mode5", "mode6"


class _Response:
    def __init__(self, success: bool, message: str, error_code: int = 0) -> None:
        self._success, self._message, self._code = success, message, error_code

    def success(self) -> bool:
        return self._success

    def message(self) -> str:
        return self._message

    def error_code(self) -> int:
        return self._code

    def request_id(self) -> str:
        return "r"


class _Client:
    """Records every call; ``hold[name]`` (an Event) keeps that call open until set. No ``Stop``, like the v2.1.1
    wheel's ``IgrisC_Client``."""

    def __init__(self) -> None:
        self.calls: list[tuple] = []
        self.answers: dict[str, _Response] = {}
        self.hold: dict[str, threading.Event] = {}
        self._lock = threading.Lock()

    def _answer(self, name: str, *call) -> _Response:
        with self._lock:
            self.calls.append((name, *call))
        gate = self.hold.get(name)
        if gate is not None:
            gate.wait(WAIT_S)
        return self.answers.get(name, _Response(True, f"{name} accepted"))

    def SendControlModeCommand(self, command, preset, cyclic, timeout_ms):
        return self._answer(f"mode{command}", preset, timeout_ms)

    def InitHand(self, timeout_ms):
        return self._answer("hand", timeout_ms)

    def SendMujocoSimCmd(self, command, timeout_ms):
        return self._answer("sim", command, timeout_ms)


class _StoppableClient(_Client):
    def __init__(self) -> None:
        super().__init__()
        self.stopped = False

    def Stop(self):
        self.stopped = True


class _Channel:
    sdk = SDK

    @staticmethod
    def resolve(topic: str) -> str:
        return f"ns/{topic}"


class _Mode:
    """robotstate as ``RobotModeSubscriber.latest_status`` gives it."""

    def __init__(self, state: int | None = None, age: float = 0.1) -> None:
        self.state, self.age = state, age

    def __call__(self):
        return None if self.state is None else (self.state, 0, self.age)


@pytest.fixture
def client():
    fake = _Client()
    robot = ControlModeClient(_Channel(), client=fake, sim_reset=True)
    robot.fake = fake
    yield robot
    for gate in fake.hold.values():
        gate.set()
    robot.close(timeout=WAIT_S)


def _registry(robot, mode=None, *, simulator=False, **kwargs) -> ControlRegistry:
    return ControlRegistry(robot_command_entries(robot, mode or _Mode(), STATES, simulator=simulator, **kwargs))


def _request(item: str, state: TeleopState = TeleopState.PAUSED, request_id: int = 1) -> ControlRequestInfo:
    return ControlRequestInfo(request_id=request_id, item=item, teleop_state=state)


def _wait(answer: Deferred):
    deadline = time.monotonic() + WAIT_S
    while answer.result() is None and time.monotonic() < deadline:
        time.sleep(0.005)
    return answer.result()


def _until(condition) -> None:
    deadline = time.monotonic() + WAIT_S
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.005)


def test_items_are_robot_page_commands_in_the_planned_order() -> None:
    assert [command.item.id for command in COMMANDS] == [*ALL_IDS, ITEM_SIM_RESET]
    assert [command.item.label for command in COMMANDS] == [
        "HOLD",
        "HOME",
        "WALK",
        "LOW",
        "WALK LOW",
        "HAND INIT",
        "SIM RESET",
    ]
    for command in COMMANDS:
        item = command.item
        assert item.kind is ControlKind.COMMAND and item.page is ControlPage.ROBOT and item.description
    caution = {command.item.id for command in COMMANDS if command.item.caution}
    after_resume = {command.item.id for command in COMMANDS if command.item.after_resume}
    assert caution == {ITEM_HOLD}
    assert after_resume == {ITEM_LOW, ITEM_WALK_LOW}


def test_low_sends_what_the_right_b_button_sends() -> None:
    from igris_c_teleop.robot.modes import EVENT_TO_CONTROL_MODE

    low = next(command for command in COMMANDS if command.item.id == ITEM_LOW)
    hold = next(command for command in COMMANDS if command.item.id == ITEM_HOLD)
    home = next(command for command in COMMANDS if command.item.id == ITEM_HOME)
    assert EVENT_TO_CONTROL_MODE["teleop_start"] == (low.constant, low.preset)
    assert EVENT_TO_CONTROL_MODE["stop"] == (hold.constant, hold.preset)
    assert EVENT_TO_CONTROL_MODE["go_home"] == (home.constant, home.preset)


def test_sim_reset_only_for_simulator_targets(client) -> None:
    assert [item.id for item in _registry(client).catalog()] == ALL_IDS
    assert [item.id for item in _registry(client, simulator=True).catalog()] == [*ALL_IDS, ITEM_SIM_RESET]


def test_off_switches(client) -> None:
    off = _registry(client, off="robot commands are off on the PC (--no_robot_commands)")
    assert {(s.available, s.reason) for s in off.status()} == {
        (False, "robot commands are off on the PC (--no_robot_commands)")
    }
    no_modes = _registry(client, mode_requests_off="control-mode requests are off on the PC (--no_mode_events)")
    available = {state.item for state in no_modes.status() if state.available}
    assert available == {ITEM_HAND_INIT}
    answer = no_modes.handle(_request(ITEM_HOLD))
    assert answer.outcome is ControlOutcome.REJECTED and "--no_mode_events" in answer.detail
    without_client = ControlRegistry(robot_command_entries(None, _Mode(), STATES, simulator=True))
    assert not any(state.available for state in without_client.status())
    assert client.fake.calls == []


def test_a_binding_without_a_command_shows_it_off() -> None:
    fake = _Client()
    sdk = SimpleNamespace(**{k: v for k, v in vars(SDK).items() if k != "CONTROL_MODE_CMD_LOW_LEVEL_WALKMODE_ON"})

    class Channel(_Channel):
        pass

    Channel.sdk = sdk
    robot = ControlModeClient(Channel(), client=fake)
    try:
        registry = ControlRegistry(robot_command_entries(robot, _Mode(), STATES, simulator=False))
        reasons = {state.item: state.reason for state in registry.status() if not state.available}
        assert reasons == {ITEM_WALK_LOW: "not in this igris_c_sdk binding (CONTROL_MODE_CMD_LOW_LEVEL_WALKMODE_ON)"}
    finally:
        robot.close(timeout=WAIT_S)


def test_robot_state_rules(client) -> None:
    mode = _Mode(SDK.ROBOT_STATE_STOP)
    registry = _registry(client, mode)
    reasons = {state.item: state.reason for state in registry.status() if not state.available}
    assert reasons == {ITEM_WALK: REASON_HOME_FIRST, ITEM_LOW: REASON_HOME_FIRST, ITEM_WALK_LOW: REASON_HOME_FIRST}
    walk = registry.handle(_request(ITEM_WALK))
    assert (walk.outcome, walk.detail) == (ControlOutcome.REJECTED, REASON_HOME_FIRST)
    low = registry.handle(_request(ITEM_LOW, TeleopState.ACTIVE, request_id=2))
    assert (low.outcome, low.detail) == (ControlOutcome.REJECTED, REASON_HOME_FIRST)
    for state in (SDK.ROBOT_STATE_LOW, SDK.ROBOT_STATE_WALK_LOW, SDK.ROBOT_STATE_WALK, SDK.ROBOT_STATE_NOT_READY):
        mode.state = state  # no rule but STOP's: in a low-level mode HOME and the others stay available
        assert all(entry.available for entry in registry.status()), state
    mode.state, mode.age = SDK.ROBOT_STATE_STOP, 2.5  # stale: no rule, the controller decides
    assert all(state.available for state in registry.status())
    assert client.fake.calls == []


def test_mode_settled_since_follows_the_mode_requests(client) -> None:
    assert client.mode_settled_since() == 0.0
    answers: list[ServiceAnswer] = []
    client.fake.hold[HOLD_CALL] = threading.Event()
    assert client.call_control_mode("HOLD", "CONTROL_MODE_CMD_JOINT_POSITION_HOLD", "", answers.append)
    _until(lambda: client.fake.calls)
    assert client.mode_settled_since() is None  # in flight: robotstate cannot show its result yet
    before = time.monotonic()
    client.fake.hold[HOLD_CALL].set()
    _until(lambda: answers)
    carried_out = client.mode_settled_since()
    assert carried_out is not None and carried_out >= before

    client.fake.answers[WALK_CALL] = _Response(
        False, "Cannot switch control mode while in stopped state. Please start 'HOME' motion preset.", -1
    )
    assert client.call_control_mode("WALK", "CONTROL_MODE_CMD_WALKMODE_ON", "", answers.append)
    _until(lambda: len(answers) == 2)
    assert client.mode_settled_since() == carried_out  # refused: nothing changed

    client.fake.answers[LOW_CALL] = _Response(False, "Request timeout", -1)
    assert client.call_control_mode("LOW", "CONTROL_MODE_CMD_LOW_LEVEL_JOINT_CONTROL", "", answers.append)
    _until(lambda: len(answers) == 3)
    unanswered = client.mode_settled_since()
    assert unanswered > carried_out  # no answer: the robot may still carry it out

    assert client.call_hand_init("HAND INIT", answers.append)
    _until(lambda: len(answers) == 4)
    assert client.mode_settled_since() == unanswered  # not a mode request

    assert client.request("stop")  # controller button: counts as well
    _until(lambda: client.succeeded == 1)
    assert client.mode_settled_since() > unanswered


def test_rules_wait_for_a_robotstate_received_after_a_mode_change(client) -> None:
    mode = _Mode(SDK.ROBOT_STATE_STOP, age=0.2)
    registry = _registry(client, mode)
    walk = next(entry for entry in registry.status() if entry.item == ITEM_WALK)
    assert walk.reason == REASON_HOME_FIRST
    home = registry.handle(_request(ITEM_HOME))
    assert _wait(home).outcome is ControlOutcome.ACCEPTED
    # The STOP sample was received before HOME was carried out: no rule until a newer one.
    assert all(state.available for state in registry.status())
    mode.age = 0.0  # a sample received now, after the answer
    walk = next(entry for entry in registry.status() if entry.item == ITEM_WALK)
    assert walk.reason == REASON_HOME_FIRST
    # While a mode request runs, the rules wait as well (here HOLD from the menu).
    client.fake.hold[HOLD_CALL] = threading.Event()
    hold = registry.handle(_request(ITEM_HOLD, request_id=2))
    _until(lambda: client.busy_with("hold") == "HOLD" and client.mode_settled_since() is None)
    assert all(state.available for state in registry.status())
    client.fake.hold[HOLD_CALL].set()
    assert _wait(hold).outcome is ControlOutcome.ACCEPTED


@pytest.mark.parametrize(
    "item, state, robot",
    [
        (ITEM_WALK, TeleopState.PAUSED, "ROBOT_STATE_WALK"),
        (ITEM_LOW, TeleopState.ACTIVE, "ROBOT_STATE_LOW"),
        (ITEM_WALK_LOW, TeleopState.ACTIVE, "ROBOT_STATE_WALK_LOW"),
    ],
)
def test_nothing_is_sent_when_the_robot_is_already_in_the_mode(client, item, state, robot) -> None:
    registry = _registry(client, _Mode(getattr(SDK, robot)))
    answer = registry.handle(_request(item, state))
    assert (answer.outcome, answer.detail) == (ControlOutcome.ACCEPTED, "")
    assert client.fake.calls == []


def test_headset_states(client) -> None:
    registry = _registry(client)
    for item in (ITEM_LOW, ITEM_WALK_LOW):
        paused = registry.handle(_request(item, TeleopState.PAUSED))
        assert paused.outcome is ControlOutcome.REJECTED and "only while ACTIVE" in paused.detail
    active_walk = registry.handle(_request(ITEM_WALK, TeleopState.ACTIVE))
    assert active_walk.outcome is ControlOutcome.REJECTED
    low = registry.handle(_request(ITEM_LOW, TeleopState.ACTIVE, request_id=2))
    hold = registry.handle(_request(ITEM_HOLD, TeleopState.ACTIVE, request_id=3))
    assert isinstance(low, Deferred) and isinstance(hold, Deferred)
    assert _wait(low).outcome is ControlOutcome.ACCEPTED and _wait(hold).outcome is ControlOutcome.ACCEPTED
    walk_low = registry.handle(_request(ITEM_WALK_LOW, TeleopState.ACTIVE, request_id=4))
    assert _wait(walk_low).outcome is ControlOutcome.ACCEPTED
    assert sorted(call[0] for call in client.fake.calls) == [HOLD_CALL, LOW_CALL, WALK_LOW_CALL]


def test_each_command_sends_its_service_request(client) -> None:
    registry = _registry(client, simulator=True)
    sent = {
        ITEM_HOLD: (TeleopState.PAUSED, (HOLD_CALL, "", 3000)),
        ITEM_HOME: (TeleopState.PAUSED, (HOME_CALL, "HOME", 3000)),
        ITEM_WALK: (TeleopState.STOPPED, (WALK_CALL, "", 3000)),
        ITEM_LOW: (TeleopState.ACTIVE, (LOW_CALL, "", 3000)),
        ITEM_WALK_LOW: (TeleopState.ACTIVE, (WALK_LOW_CALL, "", 3000)),
        ITEM_HAND_INIT: (TeleopState.PAUSED, ("hand", 15000)),
        ITEM_SIM_RESET: (TeleopState.STOPPED, ("sim", 3, 2000)),
    }
    for index, (item, (state, call)) in enumerate(sent.items(), start=1):
        answer = registry.handle(_request(item, state, request_id=index))
        result = _wait(answer)
        assert result.outcome is ControlOutcome.ACCEPTED, item
        assert client.fake.calls[-1] == call


def test_a_second_request_to_a_busy_service_is_busy_but_hold_is_not_held_up(client) -> None:
    client.fake.hold[WALK_CALL] = threading.Event()
    registry = _registry(client)
    walk = registry.handle(_request(ITEM_WALK, request_id=1))
    _until(lambda: client.busy_with("control-mode") == "WALK")
    home = registry.handle(_request(ITEM_HOME, request_id=2))
    assert (home.outcome, home.detail) == (ControlOutcome.BUSY, "WALK is still waiting for the robot")
    hold = registry.handle(_request(ITEM_HOLD, request_id=3))
    hand = registry.handle(_request(ITEM_HAND_INIT, request_id=4))
    assert _wait(hold).outcome is ControlOutcome.ACCEPTED and _wait(hand).outcome is ControlOutcome.ACCEPTED
    assert walk.result() is None
    client.fake.hold[WALK_CALL].set()
    assert _wait(walk).outcome is ControlOutcome.ACCEPTED
    assert (HOME_CALL, "HOME", 3000) not in client.fake.calls


def test_answers_become_results() -> None:
    request = _request(ITEM_HOME)
    accepted = answer_result(request, ServiceAnswer(True, "MOTION_PRESET accepted", 0, 0.1), 3.0)
    assert (accepted.outcome, accepted.detail, accepted.code) == (ControlOutcome.ACCEPTED, "MOTION_PRESET accepted", 0)
    refused = answer_result(request, ServiceAnswer(False, "Motion is currently in progress", -1, 0.1), 3.0)
    assert (refused.outcome, refused.detail, refused.code) == (
        ControlOutcome.REJECTED,
        "Motion is currently in progress",
        -1,
    )
    timed_out = answer_result(request, ServiceAnswer(False, "Request timeout", -1, 3.0, timed_out=True), 3.0)
    assert timed_out.outcome is ControlOutcome.FAILED
    assert timed_out.detail == "no answer from the robot within 3 s; it may still carry it out"
    raised = answer_result(request, ServiceAnswer(False, "boom", 0, 0.0, raised=True), 3.0)
    assert (raised.outcome, raised.detail) == (ControlOutcome.FAILED, "error on the PC: boom")


def test_the_sdk_timeout_is_told_apart_from_a_refusal() -> None:
    assert call_service(lambda: _Response(False, "Request timeout", -1)).timed_out
    assert not call_service(lambda: _Response(False, "Controller service request timed out", -1)).timed_out
    assert not call_service(lambda: _Response(True, "ok", 0)).timed_out

    def broken():
        raise RuntimeError("no bridge")

    raised = call_service(broken)
    assert raised.raised and not raised.success and raised.message == "no bridge"


def test_the_buttons_keep_their_own_worker(client) -> None:
    assert client.request("go_home")
    _until(lambda: client.succeeded >= 1)
    assert client.request("teleop_start")
    _until(lambda: client.succeeded >= 2)
    assert client.fake.calls == [(HOME_CALL, "HOME", 3000), (LOW_CALL, "", 3000)]


def test_close_waits_for_running_calls_then_stops_a_client_that_has_stop() -> None:
    fake = _StoppableClient()
    fake.hold["hand"] = threading.Event()
    robot = ControlModeClient(_Channel(), client=fake)
    done = threading.Event()
    assert robot.call_hand_init("HAND INIT", lambda answer: done.set())
    threading.Timer(0.1, fake.hold["hand"].set).start()
    robot.close(timeout=WAIT_S)
    assert done.is_set() and fake.stopped
    assert not robot.call_hand_init("HAND INIT", lambda answer: None)


def test_close_without_stop_like_the_wheel_client() -> None:
    fake = _Client()
    robot = ControlModeClient(_Channel(), client=fake)
    answers: list[ServiceAnswer] = []
    assert robot.call_control_mode("HOLD", "CONTROL_MODE_CMD_JOINT_POSITION_HOLD", "", answers.append)
    robot.close(timeout=WAIT_S)
    assert len(answers) == 1 and answers[0].success
    assert not robot.call_control_mode("HOLD", "CONTROL_MODE_CMD_JOINT_POSITION_HOLD", "", answers.append)


def test_the_new_options() -> None:
    args = parse_args([])
    assert (args.no_control, args.no_robot_commands, args.hand_init_timeout_ms) == (False, False, 15000)
    assert args.pdustate_dds_topic == "pdustate"
    assert parse_args(["--no_robot_commands"]).no_robot_commands
    assert parse_args(["--no_control"]).no_control
