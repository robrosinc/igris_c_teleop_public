"""``State``: one snapshot of the PC side (robot joints, producer feedback, link status).

Sent right before the EyesStereo frame it belongs to (same ``wall_ns`` /
``sim_ns``) and alone as a heartbeat while no frames are produced. A part the
sender has no value for is absent from the record: no robot state gives no
``robot`` table, no signals give neither ``feedback`` nor ``link``.
"""

from __future__ import annotations

import flatbuffers
import vr_link_downlink_generated as _fb

from .downlink import DownlinkKind, DownlinkPacket, finish_downlink
from .robot_state import RobotStateSample, append_robot_state, read_robot_state
from .signals import SignalsSample, append_feedback, append_link_status, read_signals


def build_state_payload(
    robot_state: RobotStateSample | None,
    signals: SignalsSample | None,
    *,
    seq: int,
    wall_ns: int,
    sim_ns: int = 0,
) -> bytes:
    builder = flatbuffers.Builder(640)
    robot = None if robot_state is None else append_robot_state(builder, robot_state)
    feedback = None if signals is None else append_feedback(builder, signals)
    link = None if signals is None else append_link_status(builder, signals)
    _fb.StateStart(builder)
    if robot is not None:
        _fb.StateAddRobot(builder, robot)
    if feedback is not None:
        _fb.StateAddFeedback(builder, feedback)
    if link is not None:
        _fb.StateAddLink(builder, link)
    body = _fb.StateEnd(builder)
    return finish_downlink(builder, body, _fb.Message.State, seq=seq, wall_ns=wall_ns, sim_ns=sim_ns)


def decode_state(packet: DownlinkPacket) -> tuple[RobotStateSample | None, SignalsSample | None]:
    """``(robot_state, signals)`` of a State packet; a part the sender left out is None."""

    state = packet.body(DownlinkKind.STATE, _fb.State)
    robot, feedback, link = state.Robot(), state.Feedback(), state.Link()
    robot_state = None if robot is None else read_robot_state(robot)
    signals = None if feedback is None and link is None else read_signals(feedback, link)
    return robot_state, signals
