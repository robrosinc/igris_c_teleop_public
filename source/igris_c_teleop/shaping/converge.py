"""Convergence gate: start the reference at the robot's measured pose and ramp to the operator.

Without it the reference published to the inference node jumps to the
operator's pose the moment teleoperation (re)starts or the robot enters
low-level control, and the robot follows that jump (igris_c's own SlowStart
only rate-limits the arms, once, at mode entry). The gate replaces hinge
joints of the retargeted ``qpos`` with a :class:`~.ramp.JointRamp` from
the latest ``LowState`` toward the live reference; everything downstream (FK
keybodies, finite-difference velocities, refstate overlay) is computed from
the ramped ``qpos``, so the inference node sees one consistent, slowly moving
reference. The ramp ends as soon as every hinge is within ``settle_tol`` of the
live reference (a reference already next to the robot releases at once);
``duration_s`` shapes the soft start and ``max_rate`` bounds the speed of a
large gap. By default the joints move in step (``in_step``, see
:mod:`.ramp`): one blend sized by the largest gap, so the body stays on a
path between the two postures.

Which joints. The gate ramps the hinges in ``ramp_indices`` and leaves the
others at the live reference. The producer's default set is ``upper``
(:func:`converge_qpos_indices`): shoulders, elbows, wrists and neck. Wrists and
neck reach the robot as direct joint targets, so they need the ramp; the waist
and the legs are balance joints of the whole-body policy and their reference
then follows the operator from the first frame, without a ramp. ``all`` ramps
every hinge (the behaviour before 2026-11-26).

Root pose while the ramp runs. The root (``qpos[:7]``, the torso) is not a
joint, so a joint ramp alone leaves it at the operator's live value: after a
posture change the reference shows the robot's joints under the operator's
torso tilt and height (feet far above or below the floor). With a model the
gate recomputes the root every ramp tick so that the feet of the ramped joints
stay where the live reference has its feet (:class:`FeetAnchoredRoot`): tilt
and height then follow the joint ramp, start at the pose the robot is in and
end on the live root. This applies only when a ramped joint lies between the
root and a foot; with the ``upper`` set no such joint is ramped and the root
stays live. Outside the ramp the root is never touched. The
operator's heading and horizontal position are not handled here; a resume
keeps them continuous upstream (:mod:`.anchor`).

Triggers (each starts, or restarts, the ramp):

* the headset reports ``TeleopState.RESUMING`` after any other state, or with
  a new ``resume_count`` (first Start and every Resume; the uplink
  ``Control.teleop_state`` / ``resume_id`` fields);
* the skeleton (re)connects: the first complete record after none (uplink
  silent for longer than the stale timeout, a new TCP connection, a producer
  restart), in whatever state the headset reports. Everything was reset when
  the skeleton was lost, so without this the reference of a headset that stayed
  Active jumps to the live pose. ``reconnect_trigger=False`` restores the rule
  before 2026-12-10: only a headset that sends no ``teleop_state`` (pre-2.1)
  triggers on the connection edge;
* the robot enters the low-level family (``ROBOT_STATE_LOW`` /
  ``ROBOT_STATE_WALK_LOW`` on the ``robotstate`` topic) from another mode,
  e.g. right B after a HOME preset while the headset stayed Active.

A ramp always starts from a fresh ``LowState``. A trigger without one (older
than ``lowstate_max_age_s`` or none received) waits: the gate holds the last
reference it returned (whole ``qpos``, root included, and the last hand
command) and reports ``converging``; with no earlier reference to hold it
asks the caller to publish nothing (``ConvergeStatus.publish``). The ramp
starts on the first tick a fresh ``LowState`` is there.

Resume acknowledgement: the headset stays in Resuming until this gate reports
the ``resume_count`` of that request back (``ConvergeStatus.converged_resume_count``
-> ``teleop/motion_feedback`` -> ``Signals.converged_resume_count``). The gate
does not count; it echoes the id of the RESUMING it saw start once no ramp runs
and no trigger waits while the headset still reports that id in RESUMING. A
disabled gate (``--no_converge``) echoes at once. The echo is cleared when the
skeleton is lost. A reconnection takes the id of its first record as the
request, and that id is echoed in ACTIVE as well once the reconnection ramp
ended: the headset reads an ACTIVE stream without its echo as "the producer
lost my stream" (link warning, then auto pause).

Hand command across a skeleton loss: with ``reconnect_trigger`` the rate
limiter keeps its last output, so the reconnection ramp moves the hands from
the command they were last given (nothing is published while the skeleton is
lost, the hands hold it) instead of adopting the live command at once.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from ..link.types import TeleopState

from .ramp import JointRamp, RateLimiter

logger = logging.getLogger("igris_c_teleop.shaping.converge")

# igris_c_sdk RobotState_.state() values of the modes in which lowcmd drives the joints.
# Mirrors ROBOT_STATE_LOW / ROBOT_STATE_WALK_LOW of the pinned SDK (checked at start-up
# against the binding when available, see ``low_level_modes_from_sdk``).
DEFAULT_LOW_LEVEL_MODES: frozenset[int] = frozenset({3, 6})

TRIGGER_RESUME = "teleop_state RESUMING"
TRIGGER_CONNECT = "skeleton connected (no teleop_state from this headset)"
TRIGGER_RECONNECT = "skeleton (re)connected"
TRIGGER_LOW_LEVEL = "robot entered low-level control"


def low_level_modes_from_sdk(sdk) -> frozenset[int]:
    """The low-level mode set from the binding's constants, else the pinned defaults."""

    modes = set()
    for name in ("ROBOT_STATE_LOW", "ROBOT_STATE_WALK_LOW"):
        value = getattr(sdk, name, None)
        if value is not None:
            modes.add(int(value))
    return frozenset(modes) if modes else DEFAULT_LOW_LEVEL_MODES


WAITING_LOG_PERIOD_S = 2.0
FREE_JOINT_QPOS_SIZE = 7  # root pos (3) + root quat wxyz (4), first in qpos
DEFAULT_FOOT_BODIES: tuple[str, str] = ("Link_Ankle_Roll_Left", "Link_Ankle_Roll_Right")

# Joint sets the ramp can shape. ``upper`` selects hinges by these name parts (arms and neck); the waist and the
# legs are left out.
CONVERGE_JOINT_SETS: tuple[str, ...] = ("upper", "all")
UPPER_BODY_JOINT_KEYWORDS: tuple[str, ...] = ("Shoulder", "Elbow", "Wrist", "Neck")


def converge_qpos_indices(model, joint_set: str) -> np.ndarray:
    """qpos indices of the hinges of ``joint_set`` (``upper`` or ``all``), in model order."""

    import mujoco as mj

    if joint_set not in CONVERGE_JOINT_SETS:
        raise ValueError(f"Unknown converge joint set {joint_set!r}; expected one of {CONVERGE_JOINT_SETS}.")
    indices = []
    for joint in range(model.njnt):
        if model.jnt_type[joint] != mj.mjtJoint.mjJNT_HINGE:
            continue
        name = mj.mj_id2name(model, mj.mjtObj.mjOBJ_JOINT, joint) or ""
        if joint_set == "all" or any(keyword in name for keyword in UPPER_BODY_JOINT_KEYWORDS):
            indices.append(int(model.jnt_qposadr[joint]))
    if not indices:
        raise ValueError(f"The model has no hinge joint in the {joint_set!r} set.")
    return np.array(indices, dtype=np.int64)


class ResumeEdge:
    """The headset's Start/Resume request on the uplink stream.

    True on the record that reports ``RESUMING`` after any other state, or
    ``RESUMING`` with a new ``resume_count`` (a new request whose PAUSED
    records the newest-only receiver never saw). One rule for the convergence
    gate and the operator frame anchor; each keeps its own instance.
    """

    def __init__(self) -> None:
        self._prev_state: TeleopState | None = None
        self._prev_count = 0

    def reset(self) -> None:
        self._prev_state = None
        self._prev_count = 0

    def update(self, teleop_state: TeleopState, resume_count: int) -> bool:
        resume_count = int(resume_count)
        edge = teleop_state == TeleopState.RESUMING and (
            self._prev_state != TeleopState.RESUMING or resume_count != self._prev_count
        )
        self._prev_state = teleop_state
        self._prev_count = resume_count
        return edge


class FeetAnchoredRoot:
    """Root pose that keeps the feet of a ramped joint vector on the live reference's feet.

    For each foot: ``root = live foot pose * inverse(root->foot of the ramped
    joints)``; the result is the mean of the left and right solutions (they
    agree when the ramped joints equal the live ones, so the ramp ends on the
    live root). Needs a model whose root is a free joint at ``qpos[0:7]``.
    """

    def __init__(self, model, foot_bodies: tuple[str, str] = DEFAULT_FOOT_BODIES) -> None:
        import mujoco as mj

        self._mj = mj
        self._model = model
        self._data = mj.MjData(model)
        self._feet = []
        for name in foot_bodies:
            body = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, name)
            if body < 0:
                raise ValueError(f"foot body {name!r} is not in the model")
            self._feet.append(int(body))
        # qpos entries of the joints between the root and a foot (the free joint itself excluded).
        chain: set[int] = set()
        for body in self._feet:
            while body > 0:
                first = int(model.body_jntadr[body])
                for joint in range(first, first + int(model.body_jntnum[body])):
                    if model.jnt_type[joint] != mj.mjtJoint.mjJNT_FREE:
                        chain.add(int(model.jnt_qposadr[joint]))
                body = int(model.body_parentid[body])
        self._chain_qpos = frozenset(chain)

    def moved_by(self, qpos_indices) -> bool:
        """True when changing one of these qpos entries moves a foot relative to the root."""

        return any(int(index) in self._chain_qpos for index in np.asarray(qpos_indices).reshape(-1))

    def _feet_pose(self, qpos: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        self._data.qpos[:] = qpos
        self._mj.mj_kinematics(self._model, self._data)
        return [(self._data.xpos[f].copy(), self._data.xmat[f].reshape(3, 3).copy()) for f in self._feet]

    def solve(self, q_live: np.ndarray, q_ramped: np.ndarray) -> np.ndarray:
        """``(pos xyz, quat wxyz)`` of the root for the joints of ``q_ramped``; both are full ``qpos`` vectors."""

        live = self._feet_pose(q_live)
        local = np.array(q_ramped, dtype=np.float64)
        local[:3] = 0.0
        local[3:FREE_JOINT_QPOS_SIZE] = (1.0, 0.0, 0.0, 0.0)
        relative = self._feet_pose(local)
        position = np.zeros(3)
        quat_sum = np.zeros(4)
        quat = np.zeros(4)
        for (p_live, r_live), (p_rel, r_rel) in zip(live, relative):
            r_root = r_live @ r_rel.T
            position += p_live - r_root @ p_rel
            self._mj.mju_mat2Quat(quat, r_root.reshape(-1))
            # Same hemisphere before averaging; the normalized sum of two unit quaternions is their midpoint.
            quat_sum += quat if float(quat @ quat_sum) >= 0.0 else -quat
        root = np.empty(FREE_JOINT_QPOS_SIZE)
        root[:3] = position / len(live)
        root[3:] = quat_sum / np.linalg.norm(quat_sum)
        return root


@dataclass(frozen=True)
class ConvergeStatus:
    converging: bool  # the reference is not the live one: the ramp runs, or a trigger waits for a fresh LowState
    progress: float  # smoothstep blend fraction 0..1 while converging, 1.0 when idle (informational only)
    trigger: str | None = None  # set on the tick a ramp started (log/feedback; velocity history must be dropped)
    deferred: str | None = None  # set on the tick a trigger began waiting for a fresh LowState
    residual: float = 0.0  # max |ramp output - live reference| in rad while the ramp runs, 0.0 otherwise
    waiting: bool = False  # a trigger waits for a fresh LowState; qpos holds the last returned reference
    publish: bool = True  # False only while waiting with no earlier reference to hold: nothing may go out
    converged_resume_count: int = 0  # echo of the headset's resume id whose convergence finished, 0 = none


class ConvergeGate:
    def __init__(
        self,
        hinge_indices,
        *,
        duration_s: float = 1.0,
        max_rate: float = 0.6,
        hand_rate: float = 1.0,
        lowstate_max_age_s: float = 0.5,
        low_level_modes: frozenset[int] = DEFAULT_LOW_LEVEL_MODES,
        enabled: bool = True,
        settle_tol: float = 0.02,
        in_step: bool = True,
        model=None,
        foot_bodies: tuple[str, str] = DEFAULT_FOOT_BODIES,
        ramp_indices=None,
        reconnect_trigger: bool = True,
    ) -> None:
        # hinge_indices: qpos indices of all hinges, in LowState order. ramp_indices: the ones the ramp shapes
        # (None = all); the other hinges stay at the live reference.
        self.hinge_indices = np.asarray(hinge_indices, dtype=np.int64).reshape(-1)
        ramp = self.hinge_indices if ramp_indices is None else np.asarray(ramp_indices, dtype=np.int64).reshape(-1)
        position = {int(index): slot for slot, index in enumerate(self.hinge_indices)}
        unknown = [int(index) for index in ramp if int(index) not in position]
        if ramp.size == 0 or unknown or len(set(ramp.tolist())) != ramp.size:
            raise ValueError(
                f"ramp_indices must be a non-empty, duplicate-free subset of hinge_indices (not hinges: {unknown})."
            )
        self.ramp_indices = ramp
        self._ramp_select = np.array([position[int(index)] for index in ramp], dtype=np.int64)  # slots in LowState
        self.duration_s = float(duration_s)
        self.max_rate = float(max_rate)
        self.lowstate_max_age_s = float(lowstate_max_age_s)
        self.low_level_modes = frozenset(int(m) for m in low_level_modes)
        self.enabled = bool(enabled)
        self.settle_tol = float(settle_tol)
        self.in_step = bool(in_step)
        # Every skeleton connection edge starts the ramp (False: only for a headset without teleop_state).
        self.reconnect_trigger = bool(reconnect_trigger)
        # Root follows the joint ramp only with a model (feet-anchored) and only when a ramped joint lies between
        # the root and a foot; otherwise the root stays live.
        root = None if model is None else FeetAnchoredRoot(model, foot_bodies)
        self._root: FeetAnchoredRoot | None = root if root is not None and root.moved_by(self.ramp_indices) else None
        self._ramp: JointRamp | None = None
        self._hand = RateLimiter(hand_rate)
        self._resume_edge = ResumeEdge()
        self._prev_mode: int | None = None
        self._pending: str | None = None  # trigger waiting for a fresh LowState
        self._pending_since = 0.0
        self._pending_logged: float | None = None  # time of the last "waiting" log, None before the first one
        self._held_qpos: np.ndarray | None = None  # last reference returned, held while a trigger waits
        self._resume_request = (
            0  # resume_count of the RESUMING last seen to start (0: none / headset without the field)
        )
        self._converged_resume_count = 0
        self.started = 0
        self.deferred = 0

    @property
    def active(self) -> bool:
        return self._ramp is not None

    @property
    def root_follows_ramp(self) -> bool:
        return self._root is not None

    @property
    def waiting(self) -> bool:
        return self._pending is not None

    @property
    def progress(self) -> float:
        return self._ramp.progress if self._ramp is not None else 1.0

    def reset(self) -> None:
        """Skeleton lost: drop the ramp, a waiting trigger, the held reference, the headset-state memory and the echo.

        The reconnection triggers again; the echo restarts at 0 so a headset that
        restarted cannot read the id of an earlier session as its own. With ``reconnect_trigger``
        the hand limiter keeps its last output: the reconnection ramp starts the hands there.
        """

        self._ramp = None
        self._pending = None
        self._held_qpos = None
        self._resume_edge.reset()
        self._resume_request = 0
        self._converged_resume_count = 0
        if not self.reconnect_trigger:
            self._hand.reset()

    def _triggers(
        self, teleop_state: TeleopState, connected_edge: bool, robot_mode: int | None, resume_count: int
    ) -> list[str]:
        found: list[str] = []
        if self._resume_edge.update(teleop_state, resume_count):
            found.append(TRIGGER_RESUME)
            self._resume_request = resume_count
        elif connected_edge and teleop_state == TeleopState.UNKNOWN:
            found.append(TRIGGER_CONNECT)
        elif connected_edge and self.reconnect_trigger:
            # Not RESUMING (that is the branch above): the headset kept its state across the loss, or this
            # producer started under a running headset. Its id becomes the request to echo once the ramp ended.
            found.append(TRIGGER_RECONNECT)
            self._resume_request = resume_count
        if robot_mode is not None:
            entering = (
                robot_mode in self.low_level_modes
                and self._prev_mode is not None
                and self._prev_mode not in self.low_level_modes
            )
            self._prev_mode = int(robot_mode)
            if entering:
                found.append(TRIGGER_LOW_LEVEL)
        return found

    def update(
        self,
        qpos: np.ndarray,
        *,
        now: float,
        teleop_state: TeleopState,
        connected_edge: bool,
        robot_mode: int | None,
        lowstate: tuple[np.ndarray, float] | None,
        resume_count: int = 0,
    ) -> ConvergeStatus:
        """Shape ``qpos`` in place for this tick; ``lowstate`` is ``(q31, age_s)`` or None.

        ``resume_count`` is the headset's resume id (``Control.resume_id``) of this record (0 from
        a headset without the field).
        """

        resume_count = int(resume_count)
        triggers = self._triggers(teleop_state, connected_edge, robot_mode, resume_count)
        if not self.enabled:
            # No ramp to wait for: acknowledge the request at once so the headset can leave Resuming.
            self._acknowledge(teleop_state, resume_count)
            return ConvergeStatus(False, 1.0, converged_resume_count=self._converged_resume_count)

        deferred = None
        if triggers:
            # The newest trigger replaces a running ramp or an older waiting trigger.
            if self._pending is None:
                self._pending_since = now
                self._pending_logged = None
            self._pending = triggers[0]
            self._ramp = None

        trigger = None
        if self._pending is not None:
            if lowstate is None or lowstate[1] > self.lowstate_max_age_s:
                reason = (
                    "none received"
                    if lowstate is None
                    else f"age {lowstate[1]:.2f} s > {self.lowstate_max_age_s:.2f} s"
                )
                publish = self._held_qpos is not None
                if self._pending_logged is None:
                    deferred = self._pending
                    self.deferred += 1
                if self._pending_logged is None or now - self._pending_logged >= WAITING_LOG_PERIOD_S:
                    self._pending_logged = now
                    logger.warning(
                        "convergence ramp waiting (%s) for a fresh LowState (%s) since %.1f s; %s",
                        self._pending,
                        reason,
                        now - self._pending_since,
                        "the last reference is held"
                        if publish
                        else "nothing is published (no earlier reference to hold)",
                    )
                if publish:
                    qpos[:] = self._held_qpos
                return ConvergeStatus(
                    True,
                    0.0,
                    None,
                    deferred,
                    waiting=True,
                    publish=publish,
                    converged_resume_count=self._converged_resume_count,
                )
            q0 = np.asarray(lowstate[0], dtype=np.float64).reshape(-1)
            if q0.shape != self.hinge_indices.shape:
                raise ValueError(f"LowState has {q0.size} joints, the reference has {self.hinge_indices.size}.")
            start = q0[self._ramp_select]
            gap = float(np.max(np.abs(start - qpos[self.ramp_indices])))
            self._ramp = JointRamp(
                self.ramp_indices,
                start,
                duration_s=self.duration_s,
                max_rate=self.max_rate,
                now=now,
                settle_tol=self.settle_tol,
                in_step=self.in_step,
            )
            trigger, self._pending = self._pending, None
            self.started += 1
            logger.warning(
                "convergence ramp started (%s): max gap %.3f rad over %d of %d joints, %.2f rad/s cap, joints %s, "
                "root %s",
                trigger,
                gap,
                self.ramp_indices.size,
                self.hinge_indices.size,
                self.max_rate,
                "in step" if self.in_step else f"per joint ({self.duration_s:.1f} s smoothstep)",
                "follows the ramp (feet-anchored)" if self._root is not None else "live",
            )

        converging, progress, residual = False, 1.0, 0.0
        if self._ramp is not None:
            q_live = np.array(qpos, dtype=np.float64) if self._root is not None else None
            progress = self._ramp.apply(qpos, now)
            if q_live is not None:
                # The joints are no longer the live ones: put the root where their feet meet the live reference's feet.
                qpos[:FREE_JOINT_QPOS_SIZE] = self._root.solve(q_live, qpos)
            if self._ramp.done:
                logger.warning(
                    "convergence ramp finished after %.2f s (residual %.3f rad)",
                    now - self._ramp._t0,
                    self._ramp.residual,
                )
                self._ramp = None
                progress = 1.0
            else:
                converging, residual = True, self._ramp.residual
        self._held_qpos = np.array(qpos, dtype=np.float64)
        self._acknowledge(teleop_state, resume_count)
        return ConvergeStatus(
            converging, progress, trigger, None, residual=residual, converged_resume_count=self._converged_resume_count
        )

    def _acknowledge(self, teleop_state: TeleopState, resume_count: int) -> None:
        """Echo the id of the request this gate saw start once nothing shapes or holds the reference any more.

        The request is a RESUMING edge, or a reconnection (then the headset may already be ACTIVE: without
        the echo it reports the pose stream as unanswered).
        """

        if resume_count == 0 or resume_count != self._resume_request:
            return
        answering = (TeleopState.RESUMING, TeleopState.ACTIVE) if self.reconnect_trigger else (TeleopState.RESUMING,)
        if teleop_state not in answering:
            return
        if self._ramp is not None or self._pending is not None:
            return
        if self._converged_resume_count != resume_count:
            logger.info("resume %d acknowledged: the reference follows the operator", resume_count)
        self._converged_resume_count = resume_count

    def shape_hand(self, command: np.ndarray | None, now: float) -> np.ndarray | None:
        """Rate-limit the 12-motor hand command while the ramp is active; pass through otherwise.

        While a trigger waits for a fresh LowState the last command is held (None, i.e.
        nothing to publish, before the first one).
        """

        if command is None:
            return None
        if self._pending is not None:
            held = self._hand.current
            if held is not None:
                self._hand.track(held, now)  # keep the limiter clock running: the first ramp step stays bounded
            return held
        if self._ramp is None:
            self._hand.track(command, now)
            return command
        return self._hand.limit(command, now)


__all__ = [
    "CONVERGE_JOINT_SETS",
    "DEFAULT_FOOT_BODIES",
    "DEFAULT_LOW_LEVEL_MODES",
    "TRIGGER_CONNECT",
    "TRIGGER_LOW_LEVEL",
    "TRIGGER_RECONNECT",
    "TRIGGER_RESUME",
    "UPPER_BODY_JOINT_KEYWORDS",
    "ConvergeGate",
    "ConvergeStatus",
    "FeetAnchoredRoot",
    "ResumeEdge",
    "converge_qpos_indices",
    "low_level_modes_from_sdk",
]
