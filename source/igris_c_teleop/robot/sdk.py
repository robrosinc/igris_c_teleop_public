"""Import of ``igris_c_sdk``, the Python binding of the public igris_c SDK.

It is the release wheel this repository's pixi env installs (the igris_c_sdk URL dependency in
``pyproject.toml``). Nothing imports it at module load.
"""

from __future__ import annotations

NO_SDK_HINT = (
    "Install the igris_c_sdk Python 3.12 wheel "
    "(pixi install; it is the igris_c_sdk pypi URL dependency in pyproject.toml)."
)


def import_sdk():
    """Return the ``igris_c_sdk`` module or raise ``ImportError`` with a hint."""

    try:
        import igris_c_sdk as sdk
    except ImportError as error:
        raise ImportError(f"igris_c_sdk Python binding not importable ({error}). {NO_SDK_HINT}") from error
    if not hasattr(sdk, "ChannelFactory"):
        raise ImportError(
            f"'igris_c_sdk' resolved to {getattr(sdk, '__file__', '?')} which has no ChannelFactory: this is the rosidl "
            "message package from the igris_c ROS overlay shadowing the pybind wheel. Remove the igris_c install "
            "overlay from PYTHONPATH (run through `pixi run`; scripts/activate.sh rewrites it)."
        )
    return sdk


def sdk_type(sdk, name: str):
    """Struct lookup accepting both the current (``HandCmd``) and older (``HandCmd_``) spellings."""

    for candidate in (name, f"{name}_"):
        found = getattr(sdk, candidate, None)
        if found is not None:
            return found
    raise ImportError(f"igris_c_sdk exposes neither {name!r} nor {name + '_'!r}; binding version mismatch.")


__all__ = ["NO_SDK_HINT", "import_sdk", "sdk_type"]
