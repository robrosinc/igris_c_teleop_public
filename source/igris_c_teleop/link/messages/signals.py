"""``SignalsSample``: the sender-side flags of a ``State`` record.

On the wire the sample is two tables of ``State``: ``TeleopFeedback``
(``converging``, ``arm_hold_left``/``arm_hold_right``, ``converged_resume_id``)
and ``LinkStatus`` (``source``, ``recording``, and since 3.1 the sender's DDS
domain id, namespace and interface). The sender fills the feedback
from the producer's ``teleop/motion_feedback`` DDS topic
(:mod:`.teleop_dds`); it defaults to idle when no producer reports.

HUD contract for ``converging``: an indicator while true, removed when it
drops to false (the HUD returns to its normal teleop-state display).

``converged_resume_count`` (wire: ``converged_resume_id``) echoes the headset's
``Control.resume_id``: the id of the Resuming whose convergence the producer
finished. The headset stays in Resuming until the echo equals its own id; 0
(no producer report, stale feedback) never matches.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass

import flatbuffers
import vr_link_downlink_generated as _fb

from .framing import U32_MASK


class SourceKind(enum.IntEnum):
    UNKNOWN = _fb.SourceKind.Unknown
    ROBOT = _fb.SourceKind.Robot
    MUJOCO = _fb.SourceKind.MuJoCo
    ISAAC = _fb.SourceKind.Isaac

    @classmethod
    def parse(cls, name: str) -> "SourceKind":
        try:
            return cls[str(name).upper()]
        except KeyError as error:
            raise ValueError(
                f"unknown source kind {name!r}; expected one of {[k.name.lower() for k in cls]}"
            ) from error


@dataclass(frozen=True)
class SignalsSample:
    recording: bool = False
    source: SourceKind = SourceKind.UNKNOWN
    # Teleop producer feedback; idle defaults when the producer does not report.
    converging: bool = False
    arm_hold_left: bool = False
    arm_hold_right: bool = False
    # Echo of Control.resume_id: id of the Resuming whose convergence the producer
    # finished; 0 = none. The headset leaves Resuming for Active when it equals its own id.
    converged_resume_count: int = 0
    # DDS settings of the sending process (3.1, LinkStatus.dds_*), shown on the headset's link pages.
    # -1 / empty = not reported; an empty interface also means DDS is not pinned to one.
    dds_domain_id: int = -1
    dds_namespace: str = ""
    dds_interface: str = ""


def append_feedback(builder: flatbuffers.Builder, sample: SignalsSample) -> int:
    """Append the TeleopFeedback table of ``sample`` and return its offset."""

    _fb.TeleopFeedbackStart(builder)
    _fb.TeleopFeedbackAddConverging(builder, bool(sample.converging))
    _fb.TeleopFeedbackAddArmHoldLeft(builder, bool(sample.arm_hold_left))
    _fb.TeleopFeedbackAddArmHoldRight(builder, bool(sample.arm_hold_right))
    _fb.TeleopFeedbackAddConvergedResumeId(builder, int(sample.converged_resume_count) & U32_MASK)
    return _fb.TeleopFeedbackEnd(builder)


def append_link_status(builder: flatbuffers.Builder, sample: SignalsSample) -> int:
    """Append the LinkStatus table of ``sample`` and return its offset."""

    namespace = builder.CreateString(sample.dds_namespace) if sample.dds_namespace else None
    interface = builder.CreateString(sample.dds_interface) if sample.dds_interface else None
    _fb.LinkStatusStart(builder)
    _fb.LinkStatusAddSource(builder, int(sample.source))
    _fb.LinkStatusAddRecording(builder, bool(sample.recording))
    _fb.LinkStatusAddDdsDomainId(builder, int(sample.dds_domain_id))
    if namespace is not None:
        _fb.LinkStatusAddDdsNamespace(builder, namespace)
    if interface is not None:
        _fb.LinkStatusAddDdsInterface(builder, interface)
    return _fb.LinkStatusEnd(builder)


def read_signals(feedback, link) -> SignalsSample:
    """SignalsSample from the generated TeleopFeedback and LinkStatus objects (either may be None)."""

    source = SourceKind.UNKNOWN
    if link is not None:
        try:
            source = SourceKind(link.Source())
        except ValueError:
            source = SourceKind.UNKNOWN
    return SignalsSample(
        recording=bool(link.Recording()) if link is not None else False,
        source=source,
        converging=bool(feedback.Converging()) if feedback is not None else False,
        arm_hold_left=bool(feedback.ArmHoldLeft()) if feedback is not None else False,
        arm_hold_right=bool(feedback.ArmHoldRight()) if feedback is not None else False,
        converged_resume_count=int(feedback.ConvergedResumeId()) if feedback is not None else 0,
        dds_domain_id=int(link.DdsDomainId()) if link is not None else -1,
        dds_namespace=_text(link.DdsNamespace()) if link is not None else "",
        dds_interface=_text(link.DdsInterface()) if link is not None else "",
    )


def _text(value) -> str:
    return value.decode("utf-8", "replace") if value else ""
