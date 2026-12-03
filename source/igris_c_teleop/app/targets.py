"""Robot and simulator target names.

A simulator target also answers the SDK's simulator service (``service/mujoco_sim``: reset); the
robot's bridge opens that service in simulation mode only.
"""

from __future__ import annotations

TARGETS: tuple[str, ...] = ("robot", "usb", "mujoco", "isaac", "shm")
DEFAULT_TARGET = "robot"
SIMULATOR_TARGETS: frozenset[str] = frozenset({"mujoco", "isaac", "shm"})


def is_simulator(target: str) -> bool:
    """Whether ``target`` is a simulator, the only kind of target that answers a simulator reset."""

    if target not in TARGETS:
        raise ValueError(f"unknown target {target!r}; expected one of {TARGETS}")
    return target in SIMULATOR_TARGETS


__all__ = ["DEFAULT_TARGET", "SIMULATOR_TARGETS", "TARGETS", "is_simulator"]
