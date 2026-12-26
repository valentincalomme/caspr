"""Finds out which code and data a run uses, and makes a fingerprint of them."""

import hashlib
import json
import platform
import subprocess
from collections.abc import Iterator, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from caspr.experiments.settings import RunSettings

WATCHED = ("src", "experiments", "uv.lock", "data/manifest.toml")  # what can change a result
ALONG_THE_WAY = tuple(f"training.{name}." for name in ("metrics", "checkpoints", "logging"))


@dataclass(frozen=True, kw_only=True)
class Version:
    """What a result depends on, next to the settings."""

    commit: str
    code: str
    trial: bool

    def facts(self) -> Mapping[str, str]:
        """Return everything to record."""
        card = torch.cuda.get_device_name() if torch.cuda.is_available() else "no graphics card"
        machine = f"{platform.system()} {platform.machine()}, Python {platform.python_version()}, {card}"
        return {"commit": self.commit, "code": self.code, "trial": str(self.trial), "machine": machine}


def flat(settings: RunSettings) -> dict[str, str]:
    """Write settings as lines, such as `model.size` and `128`."""
    return dict(_flat(asdict(settings), ""))


def _flat(value: object, path: str) -> Iterator[tuple[str, str]]:
    if isinstance(value, dict):
        for name, inner in value.items():
            yield from _flat(inner, f"{path}.{name}" if path else name)
    else:
        yield path, (", ".join(value) or "none") if isinstance(value, tuple) else str(value)


def fingerprint(settings: RunSettings, code: str) -> str:
    """Give the same text for the same settings, code and data. What is only kept along the way doesn't count."""
    counts = {name: value for name, value in flat(settings).items() if not name.startswith(ALONG_THE_WAY)}
    # The files that CASPr comes with are part of the code. These are not
    paths = [file.path for file in (settings.features.files or {}).values()]
    paths += [part.checkpoint for part in (settings.features, settings.model) if hasattr(part, "checkpoint")]
    for path in filter(None, paths):
        counts[f"content of {path}"] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return hashlib.sha256(json.dumps([counts, code], sort_keys=True).encode()).hexdigest()[:16]


def current_version(root: Path) -> Version:
    """Ask Git for the commit, and for what was changed since."""
    code = hashlib.sha256()
    for name in WATCHED:
        if name != "experiments":  # the settings of a run count by themselves
            code.update(_git(root, "rev-parse", f"HEAD:{name}").encode())
    return Version(
        commit=_git(root, "rev-parse", "HEAD"),
        code=code.hexdigest()[:12],
        trial=bool(_git(root, "status", "--porcelain", "--", *WATCHED)),
    )


def _git(root: Path, *arguments: str) -> str:
    done = subprocess.run(["git", *arguments], cwd=root, check=True, capture_output=True, text=True)  # noqa: S603, S607, fixed commands
    return done.stdout.strip()
