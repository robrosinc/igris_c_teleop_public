"""Convert a protocol 2 uplink recording (.vrs1) to protocol 3 records for ``--replay``.

    pixi run python tools/convert_vrs1_recording.py <in>.vrs1 [<out>.vrl3]

The input is the byte stream of a protocol 2 uplink connection: ``VRS1`` framed
``robros.vr.VRState`` records. The output is what a protocol 3 headset sends on
the same connection: a ``Hello`` and one ``OperatorState`` packet per input
record, with ``Packet.seq`` counting the records and ``Packet.time_ns`` taken
from ``VRState.timestamp_ns``. Every value is copied unchanged (float32 poses,
valid flags, controller input, hands, teleop state, resume id, record toggle
count). Records that do not decode are skipped and counted.

Reads the old records with the protocol 2 binding ``vr_link_generated``, so
this script works only while the vr_link submodule still ships that module.
"""

from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

import vr_link_generated as _old
from igris_c_teleop.link.messages.framing import UPLINK_MAX_PAYLOAD_BYTES, frame_payload
from igris_c_teleop.link.messages.uplink import build_uplink_hello_payload
from igris_c_teleop.link.network.tcp_device import BODY_JOINT_COUNT, HEAD_VALID_BIT, build_operator_record
from igris_c_teleop.link.types import ControllerInput, HandTrackingState, TeleopState, TrackedPose

VRS1_MAGIC = b"VRS1"
VRS1_HEADER_SIZE = 8
CONVERTER_SENDER = "convert_vrs1_recording"


def iter_vrs1_payloads(data: bytes):
    """Yield the VRState payload of every complete VRS1 record (resync on the magic, partial tail ignored)."""

    offset = 0
    while True:
        start = data.find(VRS1_MAGIC, offset)
        if start < 0 or start + VRS1_HEADER_SIZE > len(data):
            return
        (size,) = struct.unpack(">I", data[start + 4 : start + VRS1_HEADER_SIZE])
        if size == 0 or size > UPLINK_MAX_PAYLOAD_BYTES:
            offset = start + len(VRS1_MAGIC)
            continue
        end = start + VRS1_HEADER_SIZE + size
        if end > len(data):
            return
        yield data[start + VRS1_HEADER_SIZE : end]
        offset = end


def _pose(pose) -> TrackedPose:
    return TrackedPose(
        position_m=(pose.Px(), pose.Py(), pose.Pz()),
        quat_wxyz=(pose.Qw(), pose.Qx(), pose.Qy(), pose.Qz()),
        valid=bool(pose.Valid()),
    )


def _controller(controller) -> ControllerInput:
    if controller is None:
        return ControllerInput()
    return ControllerInput(
        trigger=controller.Trigger(),
        grip=controller.Grip(),
        button_first=controller.ButtonFirst(),
        button_second=controller.ButtonSecond(),
        button_thumbstick=controller.ButtonThumbstick(),
        thumbstick=(controller.ThumbstickX(), controller.ThumbstickY()),
        tracked=bool(controller.Tracked()),
    )


def _hand(hand) -> HandTrackingState | None:
    if hand is None:
        return None
    wrist = hand.Wrist()
    return HandTrackingState(
        tracked=bool(hand.Tracked()),
        wrist=TrackedPose() if wrist is None else _pose(wrist),
        keypoints=tuple(_pose(hand.Keypoints(index)) for index in range(hand.KeypointsLength())),
    )


def convert_record(payload: bytes, seq: int) -> bytes:
    """One framed protocol 3 OperatorState record from one VRState payload (raises on a malformed payload)."""

    state = _old.VRState.GetRootAs(payload, 0)
    if state.BodyJointsLength() != BODY_JOINT_COUNT:
        raise ValueError(f"{state.BodyJointsLength()} body joints")
    joints, valid_mask = [], 0
    for index in range(BODY_JOINT_COUNT):
        pose = _pose(state.BodyJoints(index))
        joints.append((pose.position_m, pose.quat_wxyz))
        valid_mask |= int(pose.valid) << index
    head_pose = state.Head()
    head = TrackedPose() if head_pose is None else _pose(head_pose)
    valid_mask |= int(head.valid) << HEAD_VALID_BIT
    return build_operator_record(
        joints,
        valid_mask=valid_mask,
        timestamp_ns=int(state.TimestampNs()),
        head=(head.position_m, head.quat_wxyz),
        left_input=_controller(state.LeftInput()),
        right_input=_controller(state.RightInput()),
        left_hand=_hand(state.LeftHand()),
        right_hand=_hand(state.RightHand()),
        record_toggle_count=int(state.RecordToggleCount()),
        teleop_state=TeleopState.from_wire(state.TeleopState()),
        resume_count=int(state.ResumeCount()),
        seq=seq,
    )


def convert(data: bytes) -> tuple[bytes, int, int]:
    """Protocol 3 byte stream, converted record count and skipped record count for a VRS1 byte stream."""

    out = [frame_payload(build_uplink_hello_payload(seq=0, sender=CONVERTER_SENDER), UPLINK_MAX_PAYLOAD_BYTES)]
    converted = skipped = 0
    for payload in iter_vrs1_payloads(data):
        try:
            out.append(convert_record(payload, seq=converted + 1))
        except Exception:  # noqa: BLE001 - unverifiable buffer: any decoding error means a corrupt record
            skipped += 1
            continue
        converted += 1
    return b"".join(out), converted, skipped


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=Path, help="Protocol 2 recording (.vrs1).")
    parser.add_argument("output", type=Path, nargs="?", help="Output file (default: the input with suffix .vrl3).")
    args = parser.parse_args(argv)

    output = args.output if args.output is not None else args.input.with_suffix(".vrl3")
    if output.resolve() == args.input.resolve():
        parser.error("the output would overwrite the input")
    if output.exists():
        parser.error(f"{output} exists; remove it or name another output")
    stream, converted, skipped = convert(args.input.read_bytes())
    if converted == 0:
        print(f"no complete VRS1 records in {args.input}", file=sys.stderr)
        return 1
    output.write_bytes(stream)
    print(f"{args.input} -> {output}: {converted} records converted, {skipped} skipped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
