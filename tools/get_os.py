from __future__ import annotations

import platform
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping

OS_MAPPING: Final[Mapping[str, str]] = {
    "windows": "windows",
    "linux": "linux",
    "darwin": "macos",
}


class UnsupportedOSError(Exception):
    """Raise when an unsupported OS is detected."""

    def __init__(self, current: str, supported: Collection[str] = OS_MAPPING) -> None:
        message = f"{current} is not a supported OS, must be one of {supported}."
        super().__init__(message)


def get_os() -> str:
    """Returns the name of the OS such that it's compatible with `uv`.

    Raises:
        UnsupportedOSError: If the current OS isn't supported.

    Returns:
        str: uv-compatible name for the operating system.
    """
    uv_compatible_name = OS_MAPPING.get(current := platform.system().lower())

    if uv_compatible_name is None:
        raise UnsupportedOSError(current)

    return uv_compatible_name


if __name__ == "__main__":
    import sys

    sys.stdout.write(get_os())
