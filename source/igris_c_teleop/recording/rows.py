"""One ``state.jsonl`` row of a recording.

Keys and their order follow hit-execution's recorder (``igris_run/console/recording.py``): a row holds
the newest robot state, the low-level command observed on the wire and, under ``teleop``, what only a
teleoperation recording has. Keys that belong to a policy run (``targets``, ``prediction``,
``published``, ``wire_base``) stay null: this recorder sends nothing.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from ..dds.robot_topics import RobotSnapshot

TELEOP_MODE = "teleop"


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


def build_state_row(
    snapshot: "RobotSnapshot", *, record_index: int, record_epoch_ns: int, monotonic_s: float, mode: str = TELEOP_MODE
) -> dict[str, Any]:
    """The row of one recorder tick. Every topic contributes its newest sample, whatever its age."""

    row: dict[str, Any] = dict(
        record_index=int(record_index),
        record_epoch_ns=int(record_epoch_ns),
        monotonic_s=float(monotonic_s),
        mode=str(mode),
        capture_epoch_ns=None,
        body=None,
        imu=None,
        hand=None,
        last_published_base=None,
        command=None,
        targets=None,
        prediction=None,
        published=None,
        wire_base=None,
    )
    if snapshot.body is not None:
        body, imu = snapshot.body.value, snapshot.body.value.imu
        row["capture_epoch_ns"] = int(body.stamp_ns)
        row["body"] = dict(
            stamp_ns=int(body.stamp_ns),
            received_monotonic_s=snapshot.body.received_at,
            q=body.q,
            dq=body.dq,
            tau_est=body.tau_est,
            frame_id=body.frame_id,
        )
        row["imu"] = dict(
            stamp_ns=int(imu.stamp_ns),
            quat_wxyz=imu.quat_wxyz,
            gyro=imu.gyro,
            accel=imu.accel,
            orientation_valid=bool(imu.orientation_valid),
            frame_id=imu.frame_id,
        )
    if snapshot.hand is not None:
        hand = snapshot.hand.value
        row["hand"] = dict(
            stamp_ns=int(hand.stamp_ns),
            received_monotonic_s=snapshot.hand.received_at,
            value=hand.value,
            status_bits=hand.status_bits,
        )
    if snapshot.base is not None:
        base = snapshot.base.value
        row["last_published_base"] = dict(
            value=base.value, stamp_ns=int(base.stamp_ns), received_monotonic_s=snapshot.base.received_at
        )
    if snapshot.command is not None:
        command = snapshot.command.value
        row["command"] = {
            name: getattr(command, name) for name in ("q", "dq", "tau", "kp", "kd", "valid_mask", "kinematic_modes")
        }
        row["command"]["stamp_ns"] = int(command.stamp_ns)
    if snapshot.mode is not None:
        mode_sample = snapshot.mode.value
        row["robot_mode"] = dict(
            state=int(mode_sample.state), environment=int(mode_sample.environment), stamp_ns=int(mode_sample.stamp_ns)
        )
    hand_command = None
    if snapshot.hand_command is not None:
        sent = snapshot.hand_command.value
        hand_command = dict(
            stamp_ns=int(sent.stamp_ns), received_monotonic_s=snapshot.hand_command.received_at, value=sent.value
        )
    row["teleop"] = dict(
        command_received_monotonic_s=None if snapshot.command is None else snapshot.command.received_at,
        hand_command=hand_command,
    )
    return row


__all__ = ["TELEOP_MODE", "build_state_row", "json_safe"]
