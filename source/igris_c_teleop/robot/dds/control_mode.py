"""Robot service requests (``IgrisC_Client``): controller buttons and the headset menu's robot commands.

Switches the real robot's control mode, starts motions and initializes the hands. ROBROS hardware-change approval
and validation are required before running against it.

Two paths share one SDK client (it waits for each answer by request id, so calls may overlap):

* controller buttons (``request``): one worker, a bounded queue, unchanged since before the control plane;
* menu commands (``call_*``): one slot per service, so a slow service never holds another one up. A slot runs one
  call at a time and refuses a second while one runs (the caller answers BUSY). HOLD has a slot of its own because
  the bridge sends it past its command queue (interrupt path) and it must not wait behind another mode request.

The simulator reset (``SendMujocoSimCmd``) is answered only by a simulator, so it is off unless the caller enables
it for a simulator target.

``mode_settled_since`` tells the menu's rules whether a robotstate sample can show the result of this client's mode
requests (control mode from either path, simulator reset): not while one is in flight, and only a sample received
after the newest one that was carried out or not answered in time.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ..modes import EVENT_TO_CONTROL_MODE
from .channel import DdsChannel

logger = logging.getLogger("igris_c_teleop.dds")

# Bare service topic the SDK's IgrisC_Client publishes on (igris_c_sdk src/igris_c_client.cpp), matching
# igris_c_bridge dds_manager.cpp. Only informational here: the client owns the real name, and a wheel built
# from an older SDK (e.g. the 2026-09-15 build) still uses "rt/service/..." and will not reach the current
# bridge. Install the tag-pinned release wheel from pyproject.toml (`pixi install`).
CONTROL_MODE_REQUEST_TOPIC = "service/control_mode/request"
# Simulator service of the same client (reset, pause, ...). Informational as above.
SIM_RESET_REQUEST_TOPIC = "service/mujoco_sim/request"
# The SDK's own answer when no response arrived within the timeout (the v2.1.1 wheel answers every service this way:
# success False, error_code -1, "Request timeout"). The bridge's refusals use -1 too, with their own message.
SDK_TIMEOUT_MESSAGE = "Request timeout"
SDK_TIMEOUT_CODE = -1

HOLD_COMMAND = "CONTROL_MODE_CMD_JOINT_POSITION_HOLD"
SLOTS = ("hold", "control-mode", "hand-init", "sim")


@dataclass(frozen=True)
class ServiceAnswer:
    """What one service call gave. ``timed_out``: the SDK's own timeout answer (no response from the robot);
    ``raised``: the call raised on this PC (``message`` holds the error)."""

    success: bool
    message: str
    error_code: int
    elapsed_s: float
    timed_out: bool = False
    raised: bool = False


def may_change_mode(success: bool, error_code: int, message: str) -> bool:
    """Whether a mode request with this answer may have changed the robot's mode: carried out, or no answer (the
    robot may still carry it out). A refusal changed nothing."""

    return success or (error_code == SDK_TIMEOUT_CODE and message == SDK_TIMEOUT_MESSAGE)


def call_service(call: Callable[[], Any]) -> ServiceAnswer:
    """Run one blocking SDK service call and describe its ``ServiceResponse``."""

    start = time.monotonic()
    try:
        response = call()
    except Exception as exc:
        return ServiceAnswer(False, str(exc), 0, time.monotonic() - start, raised=True)
    elapsed = time.monotonic() - start
    success = bool(response.success())
    message = str(response.message())
    code = int(response.error_code())
    timed_out = not success and may_change_mode(success, code, message)
    return ServiceAnswer(success, message, code, elapsed, timed_out=timed_out)


class _ServiceSlot:
    """One worker thread that runs one call at a time; ``submit`` refuses while a call runs or waits."""

    def __init__(self, name: str) -> None:
        self.name = name
        self._cond = threading.Condition()
        self._job: tuple[str, Callable[[], None]] | None = None
        self._running = ""
        self._closed = False
        self._thread = threading.Thread(target=self._run, name=f"igris_c_teleop-{name}", daemon=True)
        self._thread.start()

    def busy_with(self) -> str:
        """Label of the call that runs or waits ("" = idle)."""

        with self._cond:
            return self._running or (self._job[0] if self._job is not None else "")

    def submit(self, label: str, job: Callable[[], None]) -> bool:
        with self._cond:
            if self._closed or self._job is not None or self._running:
                return False
            self._job = (label, job)
            self._cond.notify_all()
            return True

    def _run(self) -> None:
        while True:
            with self._cond:
                while self._job is None and not self._closed:
                    self._cond.wait()
                if self._job is None:
                    return
                label, job = self._job
                self._job = None
                self._running = label
            try:
                job()
            except Exception:  # a job reports its own errors; this keeps the slot alive
                logger.exception("Robot service slot %s: %s failed", self.name, label)
            finally:
                with self._cond:
                    self._running = ""

    def close(self, timeout: float) -> bool:
        """Refuse new calls and drop a waiting one, let a running one end; True when the thread has ended."""

        with self._cond:
            self._closed = True
            self._job = None
            self._cond.notify_all()
        self._thread.join(timeout)
        return not self._thread.is_alive()


class ControlModeClient:
    """Controller events -> ``SendControlModeCommand`` on a worker thread; menu commands on per-service slots.

    ``request`` never blocks: events queue up (bounded, newest dropped with a
    warning when full) and the worker performs the blocking service call and
    logs the response. Counters expose what happened for the periodic status
    line and for tests.

    ``call_control_mode`` / ``call_hand_init`` / ``call_sim_reset`` never block either: each starts the call on its
    service's slot and returns False when that slot is still busy (or the client is closed); ``done`` gets the
    :class:`ServiceAnswer` on the slot's thread.
    """

    def __init__(
        self,
        channel: DdsChannel,
        *,
        timeout_ms: int = 3000,
        queue_size: int = 4,
        client=None,
        mapping: dict[str, tuple[str, str]] = EVENT_TO_CONTROL_MODE,
        sim_reset: bool = False,
        sim_reset_timeout_ms: int = 2000,
        hand_init_timeout_ms: int = 15000,
    ) -> None:
        sdk = channel.sdk
        self._sdk = sdk
        self.timeout_ms = int(timeout_ms)
        self.sim_reset_timeout_ms = int(sim_reset_timeout_ms)
        self.hand_init_timeout_ms = int(hand_init_timeout_ms)
        self._commands: dict[str, tuple[Any, str]] = {}
        for event, (constant_name, preset_id) in mapping.items():
            value = getattr(sdk, constant_name, None)
            if value is None:
                raise SystemExit(
                    f"igris_c_sdk has no {constant_name!r} (needed for event {event!r}); binding version mismatch."
                )
            self._commands[event] = (value, preset_id)
        self.request_topic = channel.resolve(CONTROL_MODE_REQUEST_TOPIC)
        self.sim_reset_topic = channel.resolve(SIM_RESET_REQUEST_TOPIC)
        if client is None:
            client = sdk.IgrisC_Client()
            client.Init()
        self._client = client
        # None keeps the simulator reset off: not asked for, or a binding without it.
        self._sim_reset_command = getattr(sdk, "MUJOCO_SIM_RESET", None) if sim_reset else None
        if self._sim_reset_command is not None and not hasattr(client, "SendMujocoSimCmd"):
            self._sim_reset_command = None
        if sim_reset and self._sim_reset_command is None:
            logger.warning("Simulator reset unavailable: igris_c_sdk has no MUJOCO_SIM_RESET / SendMujocoSimCmd.")
        self._queue: queue.Queue = queue.Queue(maxsize=max(1, int(queue_size)))
        self._closed = False
        self.requested = 0
        self.dropped = 0
        self.succeeded = 0
        self.failed = 0
        self._worker = threading.Thread(target=self._run, name="igris_c_teleop-control-mode", daemon=True)
        self._worker.start()
        # Menu commands: one slot per service (HOLD apart, see the module docstring).
        self._slots = {name: _ServiceSlot(name) for name in SLOTS}
        # Mode requests in flight and when the newest one that may have changed the mode ended (monotonic).
        self._mode_lock = threading.Lock()
        self._mode_calls = 0
        self._mode_changed = 0.0

    @property
    def events(self) -> tuple[str, ...]:
        return tuple(self._commands)

    @property
    def sim_reset_available(self) -> bool:
        return self._sim_reset_command is not None

    @property
    def hand_init_available(self) -> bool:
        return hasattr(self._client, "InitHand")

    def has_command(self, constant_name: str) -> bool:
        """Whether the binding has this ``ControlModeCommandType`` constant."""

        return isinstance(getattr(self._sdk, constant_name, None), int)

    def request(self, event: str) -> bool:
        """Queue one control-mode request; False when unknown, closed or the queue is full."""

        if event not in self._commands:
            logger.warning("Unknown control-mode event %r ignored.", event)
            return False
        if self._closed:
            return False
        try:
            self._queue.put_nowait(event)
        except queue.Full:
            self.dropped += 1
            logger.warning("Control-mode request %r dropped: %d requests still pending.", event, self._queue.qsize())
            return False
        self.requested += 1
        return True

    def _run(self) -> None:
        while True:
            event = self._queue.get()
            if event is None:
                return
            command_type, preset_id = self._commands[event]
            self._mode_call_started()
            try:
                response = self._client.SendControlModeCommand(command_type, preset_id, False, self.timeout_ms)
            except Exception as exc:
                self._mode_call_ended(False)
                self.failed += 1
                logger.error("Control-mode request %r raised: %s", event, exc)
                continue
            self._mode_call_ended(may_change_mode(response.success(), response.error_code(), response.message()))
            if response.success():
                self.succeeded += 1
                logger.warning(
                    "Control-mode request %r accepted (%s%s): request_id=%s message=%r",
                    event,
                    command_type,
                    f" preset={preset_id}" if preset_id else "",
                    response.request_id(),
                    response.message(),
                )
            else:
                self.failed += 1
                logger.error(
                    "Control-mode request %r FAILED: error_code=%s message=%r request_id=%s",
                    event,
                    response.error_code(),
                    response.message(),
                    response.request_id(),
                )

    # --- mode requests in flight -------------------------------------------------------------------------------

    def _mode_call_started(self) -> None:
        with self._mode_lock:
            self._mode_calls += 1

    def _mode_call_ended(self, changed: bool) -> None:
        with self._mode_lock:
            self._mode_calls -= 1
            if changed:
                self._mode_changed = time.monotonic()

    def mode_settled_since(self) -> float | None:
        """None while a mode request of this client runs; else the monotonic time after which a robotstate sample
        shows the result of every one so far (0.0 before the first)."""

        with self._mode_lock:
            return None if self._mode_calls else self._mode_changed

    # --- menu commands -----------------------------------------------------------------------------------------

    @staticmethod
    def control_mode_slot(constant_name: str) -> str:
        """The slot a ``ControlModeCommandType`` runs on."""

        return "hold" if constant_name == HOLD_COMMAND else "control-mode"

    def busy_with(self, slot: str) -> str:
        """The label of the menu command running or waiting on ``slot`` ("" = idle)."""

        return self._slots[slot].busy_with()

    def timeout_s(self, slot: str) -> float:
        """The service timeout of ``slot``, in seconds."""

        millis = {"hand-init": self.hand_init_timeout_ms, "sim": self.sim_reset_timeout_ms}.get(slot, self.timeout_ms)
        return millis / 1000.0

    def _submit(
        self,
        slot: str,
        label: str,
        call: Callable[[], Any],
        done: Callable[[ServiceAnswer], None],
        *,
        mode: bool = True,
    ) -> bool:
        """Start ``call`` on ``slot``; ``mode``: it may change the robot's mode (see ``mode_settled_since``)."""

        if self._closed:
            return False

        def job() -> None:
            changed = False
            if mode:
                self._mode_call_started()
            try:
                answer = call_service(call)
                changed = answer.success or answer.timed_out
            finally:
                if mode:
                    self._mode_call_ended(changed)
            if answer.success:
                logger.warning("Robot command %s accepted (%.2f s): %s", label, answer.elapsed_s, answer.message)
            else:
                logger.error(
                    "Robot command %s %s (%.2f s): error_code=%s message=%r",
                    label,
                    "got no answer" if answer.timed_out else "raised" if answer.raised else "refused",
                    answer.elapsed_s,
                    answer.error_code,
                    answer.message,
                )
            done(answer)

        return self._slots[slot].submit(label, job)

    def call_control_mode(
        self, label: str, constant_name: str, preset_id: str, done: Callable[[ServiceAnswer], None]
    ) -> bool:
        """Send ``ControlModeCommandType.<constant_name>`` (with ``preset_id`` for a motion preset) for the menu."""

        command = getattr(self._sdk, constant_name)
        return self._submit(
            self.control_mode_slot(constant_name),
            label,
            lambda: self._client.SendControlModeCommand(command, preset_id, False, self.timeout_ms),
            done,
        )

    def call_hand_init(self, label: str, done: Callable[[ServiceAnswer], None]) -> bool:
        return self._submit(
            "hand-init", label, lambda: self._client.InitHand(self.hand_init_timeout_ms), done, mode=False
        )

    def call_sim_reset(self, label: str, done: Callable[[ServiceAnswer], None]) -> bool:
        """Reset the simulator; False also when the reset is off (not a simulator target, or not in the binding)."""

        command = self._sim_reset_command
        if command is None:
            return False
        return self._submit(
            "sim", label, lambda: self._client.SendMujocoSimCmd(command, self.sim_reset_timeout_ms), done
        )

    def pending(self) -> int:
        return self._queue.qsize()

    def close(self, timeout: float | None = None) -> None:
        """Stop accepting requests, wait for in-flight service calls, then stop the client when the binding can.

        A binding with ``IgrisC_Client.Stop`` is stopped here, before the caller releases the DDS channel. The
        v2.1.1 wheel has none: its client goes with this object, as before the control plane.
        """

        if self._closed:
            return
        self._closed = True
        self._queue.put(None)
        longest_ms = max(self.timeout_ms, self.hand_init_timeout_ms, self.sim_reset_timeout_ms)
        deadline = time.monotonic() + (timeout if timeout is not None else longest_ms / 1000.0 + 1.0)
        self._worker.join(max(0.0, deadline - time.monotonic()))
        ended = not self._worker.is_alive()
        for slot in self._slots.values():
            ended = slot.close(max(0.0, deadline - time.monotonic())) and ended
        if not ended:
            logger.warning("Robot service worker still running after close; a service call is hanging.")
            return
        stop = getattr(self._client, "Stop", None)
        if stop is not None:
            try:
                stop()
            except Exception as exc:  # teardown must not mask the run's outcome
                logger.warning("igris_c_sdk IgrisC_Client stop failed: %s", exc)


__all__ = [
    "CONTROL_MODE_REQUEST_TOPIC",
    "HOLD_COMMAND",
    "SDK_TIMEOUT_MESSAGE",
    "SIM_RESET_REQUEST_TOPIC",
    "SLOTS",
    "ControlModeClient",
    "ServiceAnswer",
    "call_service",
]
