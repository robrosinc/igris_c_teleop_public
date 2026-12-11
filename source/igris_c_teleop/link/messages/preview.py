"""``RetargetPreview`` (3.1): the robot pose the retargeting gives for the headset's preview input.

The headset sends a live measurement in ``OperatorState.preview`` while it
shows a preview; the producer retargets it on a separate retargeting instance
and publishes the result on the ``teleop/retarget_preview`` DDS topic
(:mod:`.teleop_dds`); the stream relays each sample to the headset as this
record. Display only: the robot is never commanded with it.
"""

from __future__ import annotations

import flatbuffers
import numpy as np
import vr_link_downlink_generated as _fb

from .downlink import DownlinkKind, DownlinkPacket, finish_downlink
from .framing import FramingError
from .teleop_dds import RETARGET_PREVIEW_JOINT_COUNT, RetargetPreviewSample


def build_retarget_preview_payload(sample: RetargetPreviewSample, *, seq: int = 0, wall_ns: int = 0) -> bytes:
    joints = np.asarray(sample.joints, dtype=np.float32).reshape(-1)
    if joints.shape[0] != RETARGET_PREVIEW_JOINT_COUNT:
        raise ValueError(f"retarget preview needs {RETARGET_PREVIEW_JOINT_COUNT} joints, got {joints.shape[0]}")
    base = (*(float(v) for v in sample.base_position_m), *(float(v) for v in sample.base_quat_wxyz))
    if len(base) != 7:
        raise ValueError("retarget preview base needs a position (3) and a wxyz quaternion (4)")
    if not np.all(np.isfinite(joints)) or not np.all(np.isfinite(base)):
        raise ValueError("retarget preview contains non-finite values")
    builder = flatbuffers.Builder(256)
    joints_offset = builder.CreateNumpyVector(joints)
    _fb.RetargetPreviewStart(builder)
    _fb.RetargetPreviewAddJoints(builder, joints_offset)
    _fb.RetargetPreviewAddBase(builder, _fb.CreatePose(builder, *base, True))
    body = _fb.RetargetPreviewEnd(builder)
    return finish_downlink(builder, body, _fb.Message.RetargetPreview, seq=seq, wall_ns=wall_ns)


def decode_retarget_preview(packet: DownlinkPacket) -> RetargetPreviewSample:
    """The sample of a RetargetPreview packet (``stamp_ns`` = ``Packet.wall_ns``, ``seq`` = ``Packet.seq``)."""

    preview = packet.body(DownlinkKind.RETARGET_PREVIEW, _fb.RetargetPreview)
    base = preview.Base()
    if preview.JointsLength() != RETARGET_PREVIEW_JOINT_COUNT or base is None:
        raise FramingError(
            f"RetargetPreview needs {RETARGET_PREVIEW_JOINT_COUNT} joints and a base pose "
            f"(got {preview.JointsLength()} joints, base {'missing' if base is None else 'present'})"
        )
    return RetargetPreviewSample(
        joints=tuple(float(v) for v in preview.JointsAsNumpy()),
        base_position_m=(base.Px(), base.Py(), base.Pz()),
        base_quat_wxyz=(base.Qw(), base.Qx(), base.Qy(), base.Qz()),
        seq=int(packet.seq),
        stamp_ns=int(packet.wall_ns),
    )


__all__ = ["build_retarget_preview_payload", "decode_retarget_preview"]
