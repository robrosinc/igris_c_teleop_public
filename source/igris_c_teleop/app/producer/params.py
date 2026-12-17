"""TeleopParams: the producer's tunable values, grouped by the stage that uses them.

Read once from the command line (:meth:`TeleopParams.from_args`) and frozen: they are the start values. Three of them
may change while the producer runs, through the control plane (:mod:`.settings`, section TELEOP · PC): the walk
maxima and the converge rate cap. The change goes to the stage object that uses the value, not here. Endpoints,
topics, rates and the switches that turn a whole output on or off are not parameters: they stay command-line
options, read where the endpoints are opened (:mod:`.io`).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass


@dataclass(frozen=True)
class RetargetParams:
    """Retargeting of the operator's skeleton (GMR, neck override) and hands."""

    human_height_m: float
    """Operator height passed to GMR (``--actual_human_height``)."""
    neck_yaw_sign: float
    """-1.0 negates the HMD-derived neck yaw (``--invert_neck_yaw``), else 1.0."""
    neck_pitch_sign: float
    """-1.0 negates the HMD-derived neck pitch (``--invert_neck_pitch``), else 1.0."""
    finger_source: str
    """``auto``, ``hand``, ``grip`` or ``none`` (``--finger_source``)."""


@dataclass(frozen=True)
class WalkParams:
    """Thumbstick walking (cmd_vel)."""

    max_linear_m_s: float
    """vx, vy at full left-stick deflection (``--walk_max_linear``)."""
    max_yaw_rate_rad_s: float
    """Yaw rate at full right-stick deflection (``--walk_max_yaw_rate``)."""
    deadzone: float
    """Stick deadzone in [0, 1) (``--walk_deadzone``)."""
    invert_lateral: bool
    """Flip the left-stick x -> vy sign (``--walk_invert_lateral``)."""
    invert_yaw: bool
    """Flip the right-stick x -> yaw rate sign (``--walk_invert_yaw``)."""
    stream_idle: bool
    """Stream cmd_vel for the whole Active time, idle zeros included (``--walk_stream_idle``)."""


@dataclass(frozen=True)
class ConvergeParams:
    """Convergence ramp from the robot's measured joints, and the resume anchor."""

    enabled: bool
    """Ramp on (not ``--no_converge``). It also needs DDS LowState, which ``--reference_only`` does not read."""
    seconds: float
    """Shortest blend time (``--converge_seconds``)."""
    max_rate_rad_s: float
    """Per-joint rate cap, 0 = no cap (``--converge_max_rad_s``)."""
    hand_rate: float
    """Normalized hand command rate cap in 1/s (``--converge_hand_rate``)."""
    in_step: bool
    """Stretch the blend so all joints move in step (not ``--converge_per_joint``)."""
    joints: str
    """Joint set the ramp shapes: ``upper`` or ``all`` (``--converge_joints``)."""
    ramp_root: bool
    """Recompute the root from the ramped joints, feet kept on the live reference (not ``--no_converge_root``)."""
    lowstate_max_age_s: float
    """A trigger with an older LowState waits for a fresh one (``--lowstate_max_age``)."""
    reconnect_trigger: bool
    """A skeleton (re)connection is handled like a resume (not ``--no_reconnect_converge``)."""
    resume_anchor: bool
    """Align the operator's heading and position at a Start/Resume (not ``--no_resume_anchor``)."""


@dataclass(frozen=True)
class ArmHoldParams:
    """Arm hold while a bare hand is untracked."""

    enabled: bool
    """``--arm_hold on``."""
    release_stable_s: float
    """The hand must be tracked this long before the hold releases (``--arm_hold_release_s``)."""
    release_rate_rad_s: float
    """Rate cap of the release ramp (``--arm_hold_release_rad_s``)."""


@dataclass(frozen=True)
class TeleopParams:
    """The producer's tunable values."""

    retarget: RetargetParams
    walk: WalkParams
    converge: ConvergeParams
    arm_hold: ArmHoldParams

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> TeleopParams:
        """The values of the producer's command line (:func:`.cli.parse_args`)."""

        return cls(
            retarget=RetargetParams(
                human_height_m=args.actual_human_height,
                neck_yaw_sign=-1.0 if args.invert_neck_yaw else 1.0,
                neck_pitch_sign=-1.0 if args.invert_neck_pitch else 1.0,
                finger_source=args.finger_source,
            ),
            walk=WalkParams(
                max_linear_m_s=args.walk_max_linear,
                max_yaw_rate_rad_s=args.walk_max_yaw_rate,
                deadzone=args.walk_deadzone,
                invert_lateral=args.walk_invert_lateral,
                invert_yaw=args.walk_invert_yaw,
                stream_idle=args.walk_stream_idle,
            ),
            converge=ConvergeParams(
                enabled=not args.no_converge,
                seconds=args.converge_seconds,
                max_rate_rad_s=args.converge_max_rad_s,
                hand_rate=args.converge_hand_rate,
                in_step=not args.converge_per_joint,
                joints=args.converge_joints,
                ramp_root=not args.no_converge_root,
                lowstate_max_age_s=args.lowstate_max_age,
                reconnect_trigger=not args.no_reconnect_converge,
                resume_anchor=not args.no_resume_anchor,
            ),
            arm_hold=ArmHoldParams(
                enabled=args.arm_hold == "on",
                release_stable_s=args.arm_hold_release_s,
                release_rate_rad_s=args.arm_hold_release_rad_s,
            ),
        )


__all__ = ["ArmHoldParams", "ConvergeParams", "RetargetParams", "TeleopParams", "WalkParams"]
