"""Subset of GMR (General Motion Retargeting) used by the IGRIS-C teleop producer.

Copied from ``robrosinc/GMR`` f3f78b1 (fork of ``YanjieZe/GMR``, MIT, see ``LICENSE`` in this folder):
the mink-based retargeter, the IGRIS-C IK configuration and robot model, the hand command mapping and
the motion utilities of the reference frame. The other human sources, robots and dataset tools of GMR
are not part of this repository.

Importing this package loads nothing heavy; ``motion_retarget`` imports mink and mujoco.
"""

from .params import ASSET_ROOT, IK_CONFIG_DICT, IK_CONFIG_ROOT, ROBOT_BASE_DICT, ROBOT_XML_DICT, VIEWER_CAM_DISTANCE_DICT


def __getattr__(name: str):
    # Lazy: keeps ``import igris_c_teleop.retarget.gmr`` free of mink / mujoco.
    if name == "GeneralMotionRetargeting":
        from .motion_retarget import GeneralMotionRetargeting

        return GeneralMotionRetargeting
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ASSET_ROOT",
    "IK_CONFIG_DICT",
    "IK_CONFIG_ROOT",
    "ROBOT_BASE_DICT",
    "ROBOT_XML_DICT",
    "VIEWER_CAM_DISTANCE_DICT",
    "GeneralMotionRetargeting",
]
