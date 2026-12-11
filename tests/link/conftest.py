"""Tests of ``igris_c_teleop.link`` (moved here from the vr_link repository).

They must exercise this checkout, not another installed copy of the package.
"""

from __future__ import annotations

import sys
from pathlib import Path

import igris_c_teleop.link

REPO_ROOT = Path(__file__).resolve().parents[2]

# The calibration tools are plain scripts of <repo>/tools; tests import them as top-level modules.
sys.path.insert(0, str(REPO_ROOT / "tools"))

assert Path(igris_c_teleop.link.__file__).resolve().is_relative_to(REPO_ROOT / "source"), (
    f"igris_c_teleop.link resolved outside this checkout: {igris_c_teleop.link.__file__}"
)
