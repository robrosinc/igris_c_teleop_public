"""``Calibration`` message (the request for it is the uplink ``CalibrationRequest``, see :mod:`.uplink`).

The mapping shape is the one :mod:`..calibration.schema` validates::

    {"image_width": int, "image_height": int,
     "left":  {"fx","fy","cx","cy","k1","k2","k3","k4", "r": [9 floats]},
     "right": {...}}

so file loaders, ideal-model generators and this wire form share one type.

``CalibrationUnavailable`` (3.1) is what port 9101 answers instead when the PC
has no calibration: a reason and a free text for the headset's message.
"""

from __future__ import annotations

import enum
from typing import Any, Dict, Mapping, Tuple

import flatbuffers
import numpy as np
import vr_link_downlink_generated as _fb

from ..calibration.schema import CAMERA_FIELDS, SIDES, validate_calibration
from .downlink import DownlinkKind, DownlinkPacket, finish_downlink

_ADDERS = {
    "fx": _fb.CameraModelAddFx,
    "fy": _fb.CameraModelAddFy,
    "cx": _fb.CameraModelAddCx,
    "cy": _fb.CameraModelAddCy,
    "k1": _fb.CameraModelAddK1,
    "k2": _fb.CameraModelAddK2,
    "k3": _fb.CameraModelAddK3,
    "k4": _fb.CameraModelAddK4,
}


def _build_camera(builder: flatbuffers.Builder, cam: Mapping[str, Any]) -> int:
    r = builder.CreateNumpyVector(np.asarray(cam["r"], dtype=np.float32))
    _fb.CameraModelStart(builder)
    for key in CAMERA_FIELDS:
        _ADDERS[key](builder, float(cam[key]))
    _fb.CameraModelAddR(builder, r)
    return _fb.CameraModelEnd(builder)


def build_calibration_payload(cal: Mapping[str, Any], *, seq: int = 0, wall_ns: int = 0, sim_ns: int = 0) -> bytes:
    cal = validate_calibration(cal)
    builder = flatbuffers.Builder(512)
    left = _build_camera(builder, cal["left"])
    right = _build_camera(builder, cal["right"])
    _fb.CalibrationStart(builder)
    _fb.CalibrationAddImageWidth(builder, cal["image_width"])
    _fb.CalibrationAddImageHeight(builder, cal["image_height"])
    _fb.CalibrationAddLeft(builder, left)
    _fb.CalibrationAddRight(builder, right)
    body = _fb.CalibrationEnd(builder)
    return finish_downlink(builder, body, _fb.Message.Calibration, seq=seq, wall_ns=wall_ns, sim_ns=sim_ns)


def _camera_to_dict(cam) -> Dict[str, Any]:
    if cam is None:
        raise ValueError("Calibration is missing a camera")
    out: Dict[str, Any] = {
        "fx": cam.Fx(),
        "fy": cam.Fy(),
        "cx": cam.Cx(),
        "cy": cam.Cy(),
        "k1": cam.K1(),
        "k2": cam.K2(),
        "k3": cam.K3(),
        "k4": cam.K4(),
    }
    out["r"] = [float(v) for v in cam.RAsNumpy()] if cam.RLength() else []
    return out


def decode_calibration(packet: DownlinkPacket) -> Dict[str, Any]:
    """Decode to the validated mapping shape (raises CalibrationError on bad content)."""

    cal = packet.body(DownlinkKind.CALIBRATION, _fb.Calibration)
    raw = {"image_width": cal.ImageWidth(), "image_height": cal.ImageHeight()}
    for side, getter in zip(SIDES, (cal.Left, cal.Right)):
        raw[side] = _camera_to_dict(getter())
    return validate_calibration(raw)


class CalibrationUnavailableReason(enum.IntEnum):
    """Why the PC has no calibration to send (wire ``CalibrationUnavailable.reason``, 3.1)."""

    UNKNOWN = _fb.CalibrationUnavailableReason.Unknown
    NOT_CONFIGURED = _fb.CalibrationUnavailableReason.NotConfigured
    FILE_MISSING = _fb.CalibrationUnavailableReason.FileMissing
    FILE_INVALID = _fb.CalibrationUnavailableReason.FileInvalid
    NOT_READY = _fb.CalibrationUnavailableReason.NotReady


def build_calibration_unavailable_payload(
    reason: CalibrationUnavailableReason, detail: str = "", *, seq: int = 0, wall_ns: int = 0
) -> bytes:
    """The reply to a ``CalibrationRequest`` when there is no ``Calibration``."""

    builder = flatbuffers.Builder(128)
    detail_offset = builder.CreateString(detail) if detail else None
    _fb.CalibrationUnavailableStart(builder)
    _fb.CalibrationUnavailableAddReason(builder, int(CalibrationUnavailableReason(reason)))
    if detail_offset is not None:
        _fb.CalibrationUnavailableAddDetail(builder, detail_offset)
    body = _fb.CalibrationUnavailableEnd(builder)
    return finish_downlink(builder, body, _fb.Message.CalibrationUnavailable, seq=seq, wall_ns=wall_ns)


def decode_calibration_unavailable(packet: DownlinkPacket) -> Tuple[CalibrationUnavailableReason, str]:
    """``(reason, detail)``; a reason value of a newer minor version reads as UNKNOWN."""

    body = packet.body(DownlinkKind.CALIBRATION_UNAVAILABLE, _fb.CalibrationUnavailable)
    try:
        reason = CalibrationUnavailableReason(body.Reason())
    except ValueError:
        reason = CalibrationUnavailableReason.UNKNOWN
    detail = body.Detail()
    return reason, detail.decode("utf-8", "replace") if detail else ""
