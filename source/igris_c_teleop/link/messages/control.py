"""Control plane records (vr_link 3.2, port 9102): the PC's items, their state, requests and results.

The PC side owns a list of control items (robot readouts, robot commands, its own settings); the headset draws each
item by its kind and sends a ``ControlRequest`` (uplink) to change one. On the 9102 connection of a headset whose
``Hello`` says 3.2 the PC sends, as downlink packets, its own ``Hello``, a ``ControlCatalog`` (the item list, whole),
``ControlStatus`` records (every item's state, a level: the newest replaces the previous one) and one
``ControlResult`` per request it read (an event). Rules: ``thirdparty/vr_link/README.md``, "Control plane".

This module only builds and decodes; :mod:`..network.uplink_control` sends them and ``igris_c_teleop.control`` decides
their content. Display texts are English free text, shown by the headset as sent.
"""

from __future__ import annotations

import enum
import math
from collections.abc import Sequence
from dataclasses import dataclass

import flatbuffers
import vr_link_downlink_generated as _down
import vr_link_uplink_generated as _up

from ..types import TeleopState
from .downlink import DownlinkKind, DownlinkPacket, finish_downlink
from .framing import U32_MASK, FramingError
from .uplink import UplinkKind, UplinkPacket, finish_uplink

_INT32_MIN, _INT32_MAX = -(2**31), 2**31 - 1


class ControlKind(enum.IntEnum):
    """``ControlItem.kind``; a headset skips a kind it does not know."""

    UNKNOWN = _down.ControlKind.Unknown
    READOUT = _down.ControlKind.Readout
    COMMAND = _down.ControlKind.Command
    NUMBER = _down.ControlKind.Number
    TOGGLE = _down.ControlKind.Toggle
    CHOICE = _down.ControlKind.Choice


class ControlPage(enum.IntEnum):
    """Where the headset menu draws an item."""

    UNKNOWN = _down.ControlPage.Unknown
    ROBOT = _down.ControlPage.Robot
    SETTINGS = _down.ControlPage.Settings


class ControlTone(enum.IntEnum):
    """How a readout's text is drawn."""

    NORMAL = _down.ControlTone.Normal
    CAUTION = _down.ControlTone.Caution
    ALARM = _down.ControlTone.Alarm


class ControlHud(enum.IntEnum):
    """When a readout also shows as a HUD chip."""

    NEVER = _down.ControlHud.Never
    ALWAYS = _down.ControlHud.Always
    WHEN_ALARM = _down.ControlHud.WhenAlarm


class ControlOutcome(enum.IntEnum):
    """``ControlResult.outcome``."""

    UNKNOWN = _down.ControlOutcome.Unknown
    ACCEPTED = _down.ControlOutcome.Accepted
    REJECTED = _down.ControlOutcome.Rejected
    FAILED = _down.ControlOutcome.Failed
    BUSY = _down.ControlOutcome.Busy


def _enum(cls, value: int):
    try:
        return cls(int(value))
    except ValueError:
        return cls(0)


@dataclass(frozen=True)
class ControlItem:
    """One entry of the catalog. ``id`` is stable and opaque to the headset; the range fields serve ``NUMBER``
    (grid ``min_value + k * step`` up to ``max_value``, both ends included), ``choices`` serves ``CHOICE``."""

    id: str
    kind: ControlKind
    label: str
    page: ControlPage = ControlPage.ROBOT
    section: str = ""
    description: str = ""
    notice: str = ""
    caution: bool = False
    after_resume: bool = False
    hud: ControlHud = ControlHud.NEVER
    min_value: float = 0.0
    max_value: float = 0.0
    step: float = 0.0
    decimals: int = 0
    unit: str = ""
    choices: tuple[str, ...] = ()


@dataclass(frozen=True)
class ControlItemState:
    """State of one item in a ``ControlStatus``. ``valid``: the PC has a value; ``age_ms``: age of the value's source
    sample when the record was built (0 for a setting); ``available`` false: requests are refused now (``reason``)."""

    item: str
    available: bool = True
    reason: str = ""
    valid: bool = False
    age_ms: int = 0
    text: str = ""
    tone: ControlTone = ControlTone.NORMAL
    number: float = 0.0
    flag: bool = False
    choice: int = 0


@dataclass(frozen=True)
class ControlRequestInfo:
    """A decoded ``ControlRequest``: ``teleop_state`` is the headset's control state when it left; ``number`` /
    ``flag`` / ``choice`` carry the value by the item's kind. ``seq`` / ``time_ns`` are the packet's."""

    request_id: int
    item: str
    teleop_state: TeleopState = TeleopState.UNKNOWN
    number: float = 0.0
    flag: bool = False
    choice: int = 0
    seq: int = 0
    time_ns: int = 0


@dataclass(frozen=True)
class ControlResultInfo:
    """The answer to one request; ``code`` / ``detail`` are the robot's error code and message when it answered."""

    request_id: int
    item: str
    outcome: ControlOutcome
    code: int = 0
    detail: str = ""


# --- PC -> headset (downlink packets on 9102) -------------------------------------------------------------------


def _append_strings(builder: flatbuffers.Builder, start_vector, values: Sequence[str]) -> int:
    offsets = [builder.CreateString(value) for value in values]
    start_vector(builder, len(offsets))
    for offset in reversed(offsets):
        builder.PrependUOffsetTRelative(offset)
    return builder.EndVector()


def _append_tables(builder: flatbuffers.Builder, start_vector, offsets: Sequence[int]) -> int:
    start_vector(builder, len(offsets))
    for offset in reversed(offsets):
        builder.PrependUOffsetTRelative(offset)
    return builder.EndVector()


def _append_item(builder: flatbuffers.Builder, item: ControlItem) -> int:
    if not item.id:
        raise ValueError("a control item needs an id")
    for name in ("min_value", "max_value", "step"):
        if not math.isfinite(getattr(item, name)):
            raise ValueError(f"control item {item.id!r}: {name} is not finite")
    if not 0 <= int(item.decimals) <= 255:
        raise ValueError(f"control item {item.id!r}: decimals {item.decimals} outside 0..255")
    s_id = builder.CreateString(item.id)
    s_section = builder.CreateString(item.section)
    s_label = builder.CreateString(item.label)
    s_description = builder.CreateString(item.description)
    s_notice = builder.CreateString(item.notice)
    s_unit = builder.CreateString(item.unit)
    v_choices = _append_strings(builder, _down.ControlItemStartChoicesVector, item.choices) if item.choices else None
    _down.ControlItemStart(builder)
    _down.ControlItemAddId(builder, s_id)
    _down.ControlItemAddKind(builder, int(item.kind))
    _down.ControlItemAddPage(builder, int(item.page))
    _down.ControlItemAddSection(builder, s_section)
    _down.ControlItemAddLabel(builder, s_label)
    _down.ControlItemAddDescription(builder, s_description)
    _down.ControlItemAddNotice(builder, s_notice)
    _down.ControlItemAddCaution(builder, bool(item.caution))
    _down.ControlItemAddAfterResume(builder, bool(item.after_resume))
    _down.ControlItemAddHud(builder, int(item.hud))
    _down.ControlItemAddMinValue(builder, float(item.min_value))
    _down.ControlItemAddMaxValue(builder, float(item.max_value))
    _down.ControlItemAddStep(builder, float(item.step))
    _down.ControlItemAddDecimals(builder, int(item.decimals))
    _down.ControlItemAddUnit(builder, s_unit)
    if v_choices is not None:
        _down.ControlItemAddChoices(builder, v_choices)
    return _down.ControlItemEnd(builder)


def build_control_catalog_payload(items: Sequence[ControlItem], *, seq: int, wall_ns: int) -> bytes:
    """``ControlCatalog``: the whole item list, in the order the headset draws it."""

    ids = [item.id for item in items]
    if len(set(ids)) != len(ids):
        raise ValueError(f"control item ids are not unique: {ids}")
    builder = flatbuffers.Builder(1024)
    offsets = [_append_item(builder, item) for item in items]
    v_items = _append_tables(builder, _down.ControlCatalogStartItemsVector, offsets)
    _down.ControlCatalogStart(builder)
    _down.ControlCatalogAddItems(builder, v_items)
    body = _down.ControlCatalogEnd(builder)
    return finish_downlink(builder, body, _down.Message.ControlCatalog, seq=seq, wall_ns=wall_ns)


def _append_item_state(builder: flatbuffers.Builder, state: ControlItemState) -> int:
    if not math.isfinite(state.number):
        raise ValueError(f"control item {state.item!r}: number is not finite")
    s_item = builder.CreateString(state.item)
    s_reason = builder.CreateString(state.reason)
    s_text = builder.CreateString(state.text)
    _down.ControlItemStateStart(builder)
    _down.ControlItemStateAddItem(builder, s_item)
    _down.ControlItemStateAddAvailable(builder, bool(state.available))
    _down.ControlItemStateAddReason(builder, s_reason)
    _down.ControlItemStateAddValid(builder, bool(state.valid))
    _down.ControlItemStateAddAgeMs(builder, min(max(int(state.age_ms), 0), U32_MASK))
    _down.ControlItemStateAddText(builder, s_text)
    _down.ControlItemStateAddTone(builder, int(state.tone))
    _down.ControlItemStateAddNumber(builder, float(state.number))
    _down.ControlItemStateAddFlag(builder, bool(state.flag))
    _down.ControlItemStateAddChoice(builder, int(state.choice))
    return _down.ControlItemStateEnd(builder)


def build_control_status_payload(states: Sequence[ControlItemState], *, seq: int, wall_ns: int) -> bytes:
    """``ControlStatus``: the state of every item (an item left out has no value and counts as unavailable)."""

    builder = flatbuffers.Builder(512)
    offsets = [_append_item_state(builder, state) for state in states]
    v_items = _append_tables(builder, _down.ControlStatusStartItemsVector, offsets)
    _down.ControlStatusStart(builder)
    _down.ControlStatusAddItems(builder, v_items)
    body = _down.ControlStatusEnd(builder)
    return finish_downlink(builder, body, _down.Message.ControlStatus, seq=seq, wall_ns=wall_ns)


def build_control_result_payload(result: ControlResultInfo, *, seq: int, wall_ns: int) -> bytes:
    """``ControlResult``: the answer to the request with ``result.request_id``."""

    if not _INT32_MIN <= int(result.code) <= _INT32_MAX:
        raise ValueError(f"result code {result.code} outside int32")
    builder = flatbuffers.Builder(128)
    s_item = builder.CreateString(result.item)
    s_detail = builder.CreateString(result.detail)
    _down.ControlResultStart(builder)
    _down.ControlResultAddRequestId(builder, int(result.request_id) & U32_MASK)
    _down.ControlResultAddItem(builder, s_item)
    _down.ControlResultAddOutcome(builder, int(result.outcome))
    _down.ControlResultAddCode(builder, int(result.code))
    _down.ControlResultAddDetail(builder, s_detail)
    body = _down.ControlResultEnd(builder)
    return finish_downlink(builder, body, _down.Message.ControlResult, seq=seq, wall_ns=wall_ns)


def _text(value: bytes | None) -> str:
    return value.decode("utf-8", "replace") if value else ""


def decode_control_catalog(packet: DownlinkPacket) -> tuple[ControlItem, ...]:
    catalog = packet.body(DownlinkKind.CONTROL_CATALOG, _down.ControlCatalog)
    items = []
    for index in range(catalog.ItemsLength()):
        entry = catalog.Items(index)
        items.append(
            ControlItem(
                id=_text(entry.Id()),
                kind=_enum(ControlKind, entry.Kind()),
                label=_text(entry.Label()),
                page=_enum(ControlPage, entry.Page()),
                section=_text(entry.Section()),
                description=_text(entry.Description()),
                notice=_text(entry.Notice()),
                caution=bool(entry.Caution()),
                after_resume=bool(entry.AfterResume()),
                hud=_enum(ControlHud, entry.Hud()),
                min_value=float(entry.MinValue()),
                max_value=float(entry.MaxValue()),
                step=float(entry.Step()),
                decimals=int(entry.Decimals()),
                unit=_text(entry.Unit()),
                choices=tuple(_text(entry.Choices(k)) for k in range(entry.ChoicesLength())),
            )
        )
    return tuple(items)


def decode_control_status(packet: DownlinkPacket) -> tuple[ControlItemState, ...]:
    status = packet.body(DownlinkKind.CONTROL_STATUS, _down.ControlStatus)
    states = []
    for index in range(status.ItemsLength()):
        entry = status.Items(index)
        states.append(
            ControlItemState(
                item=_text(entry.Item()),
                available=bool(entry.Available()),
                reason=_text(entry.Reason()),
                valid=bool(entry.Valid()),
                age_ms=int(entry.AgeMs()),
                text=_text(entry.Text()),
                tone=_enum(ControlTone, entry.Tone()),
                number=float(entry.Number()),
                flag=bool(entry.Flag()),
                choice=int(entry.Choice()),
            )
        )
    return tuple(states)


def decode_control_result(packet: DownlinkPacket) -> ControlResultInfo:
    result = packet.body(DownlinkKind.CONTROL_RESULT, _down.ControlResult)
    return ControlResultInfo(
        request_id=int(result.RequestId()),
        item=_text(result.Item()),
        outcome=_enum(ControlOutcome, result.Outcome()),
        code=int(result.Code()),
        detail=_text(result.Detail()),
    )


# --- headset -> PC (uplink packet on 9102) ----------------------------------------------------------------------


def build_control_request_payload(request: ControlRequestInfo, *, seq: int = 0, time_ns: int = 0) -> bytes:
    """The headset's side of ``ControlRequest`` (tests, diagnostics)."""

    builder = flatbuffers.Builder(64)
    s_item = builder.CreateString(request.item)
    _up.ControlRequestStart(builder)
    _up.ControlRequestAddRequestId(builder, int(request.request_id) & U32_MASK)
    _up.ControlRequestAddItem(builder, s_item)
    _up.ControlRequestAddTeleopState(builder, int(request.teleop_state))
    _up.ControlRequestAddNumber(builder, float(request.number))
    _up.ControlRequestAddFlag(builder, bool(request.flag))
    _up.ControlRequestAddChoice(builder, int(request.choice))
    body = _up.ControlRequestEnd(builder)
    return finish_uplink(builder, body, _up.Message.ControlRequest, seq=seq, time_ns=time_ns)


def decode_control_request(packet: UplinkPacket) -> ControlRequestInfo:
    """FramingError when the packet is not a request or its ``request_id`` is 0 (never valid on the wire)."""

    request = packet.body(UplinkKind.CONTROL_REQUEST, _up.ControlRequest)
    request_id = int(request.RequestId())
    if request_id == 0:
        raise FramingError("ControlRequest with request_id 0")
    return ControlRequestInfo(
        request_id=request_id,
        item=_text(request.Item()),
        teleop_state=TeleopState.from_wire(request.TeleopState()),
        number=float(request.Number()),
        flag=bool(request.Flag()),
        choice=int(request.Choice()),
        seq=int(packet.seq),
        time_ns=int(packet.time_ns),
    )


__all__ = [
    "ControlHud",
    "ControlItem",
    "ControlItemState",
    "ControlKind",
    "ControlOutcome",
    "ControlPage",
    "ControlRequestInfo",
    "ControlResultInfo",
    "ControlTone",
    "build_control_catalog_payload",
    "build_control_request_payload",
    "build_control_result_payload",
    "build_control_status_payload",
    "decode_control_catalog",
    "decode_control_request",
    "decode_control_result",
    "decode_control_status",
]
