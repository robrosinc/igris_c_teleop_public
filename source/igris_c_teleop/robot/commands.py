"""Robot commands of the control plane (vr_link 3.2): the buttons of the headset menu's ROBOT page.

DRAFT: which item is a caution, every text, and the PC's rules below are drafts. The robot team confirms them before
the commands are used on the real robot.

Items, in catalog order after the ROBOT STATUS readouts:

* CONTROL MODE: HOLD (caution), HOME, WALK;
* TELEOP: LOW, WALK LOW (``after_resume``: the headset sends them once it is Active, i.e. after the resume has
  converged); the labels are the robot's mode names, as ROBOT MODE shows them;
* HANDS: HAND INIT;
* SIMULATOR: SIM RESET, in the catalog for simulator targets only.

LOW sends what the right B button sends (``LOW_LEVEL_JOINT_CONTROL``). In WALK LOW (``LOW_LEVEL_WALKMODE_ON``) the
controller runs its walk-teleop policy on the lowcmd it receives and the hands follow handcmd
(``robotManager.cpp``); that the sticks' cmd_vel walks it, and what the upper body does while nothing sends lowcmd,
is still to be checked in the simulator.

What the robot does (igris_c 58ac12f4):

* HOLD goes past the bridge's command queue: the bridge answers "Command sent" at once, so ACCEPTED means delivered,
  not applied (``igris_c_bridge/src/shm/shm_command_writer.cpp``, interrupt path);
* while a motion preset runs, the bridge refuses every other mode request with "Motion is currently in progress"
  (same file); it waits 60 s for a motion preset and 5 s for a mode change (``configs/schemas/commands.json``);
* after HOLD the controller refuses every mode change but the safe-stop ones until HOME succeeds, and it answers a
  request for the mode it is in with "already", resetting that mode's policy
  (``igris_c_controller/src/controller/robotManager.cpp``, ``updateControlMode``).

Rules on the PC. The controller enforces its own and answers with its reason; these show that reason before the
button is pressed, and keep away a request that would disturb the robot:

* robotstate STOP: WALK, LOW and WALK LOW are unavailable, HOME first. STOP is shown after HOLD (the latch above) and
  also in damping, where the controller may accept a mode change: the rule is stricter there;
* the robot already in the requested mode: nothing is sent, the answer is ACCEPTED;
* no robotstate that shows the robot's mode now: none of these applies, the controller decides. That is: none yet,
  one older than ``status.STALE_AFTER_S``, a mode request of this PC still running (menu, controller button or
  simulator reset), or none received since the newest such request was carried out or went unanswered
  (``ControlModeClient.mode_settled_since``; at 10 Hz robotstate that gap is about 0.1 s).

Headset states: LOW and WALK LOW only while ACTIVE; HOLD in any state (a stop is never refused because of the menu's
state); every other command while STOPPED or PAUSED (the menu is open only then).

Answers: the robot's success -> ACCEPTED with its message; its refusal -> REJECTED with its code and message; no
answer within the service timeout -> FAILED (the robot may still carry it out: the bridge itself waits longer); an
error on this PC -> FAILED.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

from ..control.command import ALL_STATES, CommandEntry
from ..control.number import SETTLED_STATES
from ..control.registry import Deferred, result
from ..link.messages.control import (
    ControlItem,
    ControlKind,
    ControlOutcome,
    ControlPage,
    ControlRequestInfo,
    ControlResultInfo,
)
from ..link.types import TeleopState
from .dds.control_mode import ControlModeClient, ServiceAnswer
from .status import STALE_AFTER_S, ModeSample

SECTION_MODE = "CONTROL MODE"
SECTION_TELEOP = "TELEOP"
SECTION_HANDS = "HANDS"
SECTION_SIM = "SIMULATOR"

ITEM_HOLD = "robot.hold"
ITEM_HOME = "robot.home"
ITEM_WALK = "robot.walk"
ITEM_LOW = "robot.low"
ITEM_WALK_LOW = "robot.walk_low"
ITEM_HAND_INIT = "robot.hand_init"
ITEM_SIM_RESET = "robot.sim_reset"

REASON_HOME_FIRST = "the robot is stopped: HOME first"

_RESUME_NOTICE = "CONFIRM closes the menu and resumes. Requested when ACTIVE; pausing before that cancels it."
_ACTIVE_ONLY = frozenset({TeleopState.ACTIVE})


@dataclass(frozen=True)
class RobotCommand:
    """One button: its item and what it sends. ``slot``: the service slot of ``ControlModeClient``; ``constant`` /
    ``preset``: the ``ControlModeCommandType`` and preset id (control-mode slots); ``target``: the ``ROBOT_STATE_*``
    name the command leads to (already there = nothing to send); ``home_first``: refused while the robot is
    stopped."""

    item: ControlItem
    slot: str
    constant: str = ""
    preset: str = ""
    target: str = ""
    home_first: bool = False
    allowed_states: frozenset[TeleopState] = field(default=SETTLED_STATES)


def _item(item_id: str, label: str, section: str, description: str, notice: str = "", **extra) -> ControlItem:
    return ControlItem(
        item_id,
        ControlKind.COMMAND,
        label,
        page=ControlPage.ROBOT,
        section=section,
        description=description,
        notice=notice,
        **extra,
    )


COMMANDS: tuple[RobotCommand, ...] = (
    RobotCommand(
        _item(
            ITEM_HOLD,
            "HOLD",
            SECTION_MODE,
            "Holds every joint at its current position.",
            "A standing robot can fall. Afterwards only HOME leaves the stop.",
            caution=True,
        ),
        "hold",
        constant="CONTROL_MODE_CMD_JOINT_POSITION_HOLD",
        allowed_states=ALL_STATES,
    ),
    RobotCommand(
        _item(
            ITEM_HOME,
            "HOME",
            SECTION_MODE,
            "Go to the home motion.",
            "The robot leaves its current mode.",
        ),
        "control-mode",
        constant="CONTROL_MODE_CMD_MOTION_PRESET",
        preset="HOME",
    ),
    RobotCommand(
        _item(
            ITEM_WALK,
            "WALK",
            SECTION_MODE,
            "Walking only. The upper body does not follow you.",
        ),
        "control-mode",
        constant="CONTROL_MODE_CMD_WALKMODE_ON",
        target="ROBOT_STATE_WALK",
        home_first=True,
    ),
    RobotCommand(
        _item(
            ITEM_LOW,
            "LOW",
            SECTION_TELEOP,
            "The robot follows your body (same as the right B button).",
            _RESUME_NOTICE,
            after_resume=True,
        ),
        "control-mode",
        constant="CONTROL_MODE_CMD_LOW_LEVEL_JOINT_CONTROL",
        target="ROBOT_STATE_LOW",
        home_first=True,
        allowed_states=_ACTIVE_ONLY,
    ),
    RobotCommand(
        _item(
            ITEM_WALK_LOW,
            "WALK LOW",
            SECTION_TELEOP,
            "Walk policy. The upper body follows low-level commands (lowcmd).",
            _RESUME_NOTICE,
            after_resume=True,
        ),
        "control-mode",
        constant="CONTROL_MODE_CMD_LOW_LEVEL_WALKMODE_ON",
        target="ROBOT_STATE_WALK_LOW",
        home_first=True,
        allowed_states=_ACTIVE_ONLY,
    ),
    RobotCommand(
        _item(
            ITEM_HAND_INIT,
            "HAND INIT",
            SECTION_HANDS,
            "Initializes both hands.",
            "The fingers move during initialization.",
        ),
        "hand-init",
    ),
    RobotCommand(
        _item(
            ITEM_SIM_RESET,
            "SIM RESET",
            SECTION_SIM,
            "Resets the simulator (MuJoCo: the start keyframe).",
            "Check ROBOT MODE after it.",
        ),
        "sim",
    ),
)

_STATE_NAMES = (
    "ROBOT_STATE_STOP",
    "ROBOT_STATE_WALK",
    "ROBOT_STATE_LOW",
    "ROBOT_STATE_WALK_LOW",
)


@dataclass(frozen=True)
class CommandStates:
    """The ``ROBOT_STATE_*`` values the rules use (:func:`command_states_from_sdk`)."""

    values: Mapping[str, int]

    @property
    def stop(self) -> int:
        return self.values["ROBOT_STATE_STOP"]


def command_states_from_sdk(sdk) -> CommandStates:
    """Read the state values from the binding; exits when it lacks one."""

    missing = [name for name in _STATE_NAMES if getattr(sdk, name, None) is None]
    if missing:
        raise SystemExit(f"igris_c_sdk has no {', '.join(missing)}; binding version mismatch.")
    return CommandStates({name: int(getattr(sdk, name)) for name in _STATE_NAMES})


def answer_result(request: ControlRequestInfo, answer: ServiceAnswer, timeout_s: float) -> ControlResultInfo:
    """The control-plane result of one robot service answer (see the module docstring)."""

    if answer.success:
        return result(request, ControlOutcome.ACCEPTED, answer.message, code=answer.error_code)
    if answer.timed_out:
        return result(
            request,
            ControlOutcome.FAILED,
            f"no answer from the robot within {timeout_s:g} s; it may still carry it out",
        )
    if answer.raised:
        return result(request, ControlOutcome.FAILED, f"error on the PC: {answer.message}")
    return result(
        request, ControlOutcome.REJECTED, answer.message or "refused without a reason", code=answer.error_code
    )


def _known_state(mode: Callable[[], ModeSample | None], client: ControlModeClient | None) -> int | None:
    """The robot's mode as robotstate shows it now, or None when it may not (see the module docstring)."""

    sample = mode()
    if sample is None:
        return None
    state, _environment, age = sample
    if age > STALE_AFTER_S:
        return None
    if client is not None:
        settled = client.mode_settled_since()
        if settled is None or time.monotonic() - age < settled:
            return None
    return state


def _unavailable(command: RobotCommand, client: ControlModeClient | None, off: str, mode_requests_off: str) -> str:
    """Why ``command`` is off for the whole run ("" = on)."""

    if off:
        return off
    if command.slot in ("hold", "control-mode"):
        if mode_requests_off:
            return mode_requests_off
        if client is not None and not client.has_command(command.constant):
            return f"not in this igris_c_sdk binding ({command.constant})"
    if client is None:
        return "robot commands are off on the PC"
    if command.slot == "hand-init" and not client.hand_init_available:
        return "not in this igris_c_sdk binding (InitHand)"
    if command.slot == "sim" and not client.sim_reset_available:
        return "not in this igris_c_sdk binding (MUJOCO_SIM_RESET)"
    return ""


def _blocked(
    command: RobotCommand,
    mode: Callable[[], ModeSample | None],
    states: CommandStates,
    client: ControlModeClient | None,
) -> Callable[[], str]:
    def blocked() -> str:
        state = _known_state(mode, client)
        if state is None:
            return ""
        if command.home_first and state == states.stop:
            return REASON_HOME_FIRST
        return ""

    return blocked


def _skip(
    command: RobotCommand,
    mode: Callable[[], ModeSample | None],
    states: CommandStates,
    client: ControlModeClient | None,
) -> Callable[[], str]:
    def skip() -> str:
        if not command.target:
            return ""
        state = _known_state(mode, client)
        if state is not None and state == states.values[command.target]:
            return f"the robot is already in {command.target.removeprefix('ROBOT_STATE_').replace('_', ' ')}"
        return ""

    return skip


def _start(command: RobotCommand, client: ControlModeClient | None) -> Callable[[Deferred], str]:
    label = command.item.label

    def start(deferred: Deferred) -> str:
        if client is None:  # unavailable then; handle() never gets here
            return "robot commands are off on the PC"
        timeout_s = client.timeout_s(command.slot)

        def done(answer: ServiceAnswer) -> None:
            deferred.finish(answer_result(deferred.request, answer, timeout_s))

        if command.slot == "hand-init":
            started = client.call_hand_init(label, done)
        elif command.slot == "sim":
            started = client.call_sim_reset(label, done)
        else:
            started = client.call_control_mode(label, command.constant, command.preset, done)
        if started:
            return ""
        running = client.busy_with(command.slot)
        return f"{running} is still waiting for the robot" if running else "the PC's robot client is closed"

    return start


def robot_command_entries(
    client: ControlModeClient | None,
    mode: Callable[[], ModeSample | None],
    states: CommandStates,
    *,
    simulator: bool,
    off: str = "",
    mode_requests_off: str = "",
) -> list[CommandEntry]:
    """The ROBOT page's command entries on ``client`` (None: all off), reading ``mode()``
    (``RobotModeSubscriber.latest_status``). ``simulator``: the target is a simulator (adds SIM RESET). ``off``: why
    every command is off in this run; ``mode_requests_off``: why the control-mode commands are (HOLD .. WALK LOW)."""

    entries = []
    for command in COMMANDS:
        if command.slot == "sim" and not simulator:
            continue
        entries.append(
            CommandEntry(
                command.item,
                _start(command, client),
                unavailable=_unavailable(command, client, off, mode_requests_off),
                allowed_states=command.allowed_states,
                blocked=_blocked(command, mode, states, client),
                skip=_skip(command, mode, states, client),
            )
        )
    return entries


__all__ = [
    "COMMANDS",
    "ITEM_HAND_INIT",
    "ITEM_HOLD",
    "ITEM_HOME",
    "ITEM_LOW",
    "ITEM_SIM_RESET",
    "ITEM_WALK",
    "ITEM_WALK_LOW",
    "REASON_HOME_FIRST",
    "CommandStates",
    "RobotCommand",
    "answer_result",
    "command_states_from_sdk",
    "robot_command_entries",
]
