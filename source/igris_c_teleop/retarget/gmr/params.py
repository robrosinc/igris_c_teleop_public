"""Robot model and IK configuration tables (GMR ``params.py`` reduced to IGRIS-C)."""

import pathlib

HERE = pathlib.Path(__file__).parent
IK_CONFIG_ROOT = HERE / "ik_configs"
ASSET_ROOT = HERE / "assets"

ROBOT_XML_DICT = {
    "robros_igris_c_v2": ASSET_ROOT / "robros_igris_c_v2" / "igris_c_v2.xml",
}

# human source -> robot -> IK configuration. "vr" is the headset's 24-joint body skeleton
# (link.types.BODY_JOINT_NAMES); the file was GMR's ik_configs/xrobot_to_igris_c.json, contents unchanged.
IK_CONFIG_DICT = {
    "vr": {
        "robros_igris_c_v2": IK_CONFIG_ROOT / "vr_to_igris_c.json",
    },
}

ROBOT_BASE_DICT = {
    "robros_igris_c_v2": "base_link",
}

VIEWER_CAM_DISTANCE_DICT = {
    "robros_igris_c_v2": 3.0,
}
