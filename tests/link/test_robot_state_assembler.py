"""RobotStateAssembler: per-field sources, tolerance matching, no stale values."""

import numpy as np
import pytest

from igris_c_teleop.link.messages import SourceKind
from igris_c_teleop.link.pipeline.robot_state import (
    DdsStateBuffers,
    MatchTolerances,
    RobotStateAssembler,
    RobotStateSpec,
    SignalsProvider,
    SignalsSpec,
)

MS = 1_000_000
T = 1_700_000_000_000_000_000


def test_spec_validation_rejects_unknown_sources():
    for removed in ("shm", "redis"):
        with pytest.raises(ValueError):
            RobotStateSpec(actual=removed).validate()
    with pytest.raises(TypeError):
        RobotStateSpec(base_pose="none")  # its only source was the simulator SHM block
    with pytest.raises(ValueError):
        RobotStateAssembler(RobotStateSpec(actual="dds"))  # dds without buffers
    assert RobotStateSpec(actual="none", reference="dds").dds_fields() == {"reference"}
    assert RobotStateSpec().is_empty()


def test_reference_topic_selects_the_subscription_key():
    spec = RobotStateSpec(actual="dds", reference="dds", reference_topic="lowcmd").validate()
    assert spec.dds_fields() == {"actual", "reference"} and not spec.is_empty()
    assert spec.dds_subscriptions() == {"actual", "reference_lowcmd"}
    assert RobotStateSpec(reference="dds").dds_subscriptions() == {"reference"}  # default refstate
    assert RobotStateSpec(reference="none", reference_topic="lowcmd").dds_subscriptions() == set()
    with pytest.raises(ValueError):
        RobotStateSpec(reference="dds", reference_topic="handcmd").validate()
    with pytest.raises(ValueError):
        RobotStateSpec(reference="lowcmd").validate()  # a topic is not a source
    # The assembler treats it like any DDS field: nearest sample within the reference tolerance.
    buffers = DdsStateBuffers()
    buffers.reference.push(T - 3 * MS, np.full(31, 0.25, np.float32))
    sample = RobotStateAssembler(spec, dds=buffers).assemble(T)
    assert sample.body_reference is not None and sample.body_reference.values[0] == pytest.approx(0.25)
    assert sample.body_actual is None


def test_dds_fields_match_nearest_within_tolerance_else_invalid():
    buffers = DdsStateBuffers()
    for stamp in (T - 20 * MS, T - 3 * MS, T + 4 * MS):
        buffers.actual.push(stamp, np.full(31, stamp % 1000, np.float32))
    buffers.reference.push(T - 14 * MS, np.full(31, 7.0, np.float32))
    buffers.hand_actual.push(T - 60 * MS, np.zeros(12, np.float32))  # too old for 40 ms
    spec = RobotStateSpec(actual="dds", reference="dds", hand_actual="dds", hand_command="dds")
    assembler = RobotStateAssembler(spec, MatchTolerances(), buffers)
    sample = assembler.assemble(T)
    assert sample.body_actual.stamp_ns == T - 3 * MS  # nearest, not newest
    assert sample.body_reference.stamp_ns == T - 14 * MS  # inside 15 ms
    assert sample.hand_actual is None and sample.hand_command is None  # stale / never received
    assert sample.base_pose is None
    stats = assembler.stats()
    assert stats["actual"].hits == 1 and stats["hand_actual"].misses == 1
    assert "actual 100%" in assembler.format_stats()


def test_bad_length_dds_samples_are_ignored():
    buffers = DdsStateBuffers()
    buffers.actual.push(T, np.zeros(30, np.float32))
    assembler = RobotStateAssembler(RobotStateSpec(actual="dds"), dds=buffers)
    assert assembler.assemble(T).body_actual is None


def test_unselected_fields_stay_empty():
    buffers = DdsStateBuffers()
    buffers.actual.push(T, np.zeros(31, np.float32))
    buffers.reference.push(T + 1 * MS, np.full(31, 2.0, np.float32))
    buffers.hand_command.push(T - 30 * MS, np.linspace(0, 1, 12).astype(np.float32))
    assembler = RobotStateAssembler(RobotStateSpec(reference="dds", hand_command="dds"), dds=buffers)
    sample = assembler.assemble(T)
    assert sample.body_actual is None  # buffered but not selected
    assert sample.body_reference is not None and sample.hand_command is not None
    assert sample.base_pose is None
    assert RobotStateAssembler(RobotStateSpec()).assemble(T).is_empty()


def test_signals_provider():
    provider = SignalsProvider(SignalsSpec(source=SourceKind.MUJOCO))
    assert provider.sample().recording is False and provider.sample().source is SourceKind.MUJOCO
    assert provider.sample() == provider.sample()
    assert SignalsProvider(SignalsSpec(source=SourceKind.ROBOT)).sample().source is SourceKind.ROBOT
    for unknown in ("tape", "shm"):
        with pytest.raises(ValueError):
            SignalsSpec(recording=unknown).validate()
    with pytest.raises(ValueError):
        SignalsProvider(SignalsSpec(recording="dds"))  # needs the recording/state subscriber
