"""Option defaults from TOML: top-level keys apply to every pod, [pods.<name>] to the pod with that --name.

    # ~/.config/runpod-llm/config.toml (yours), then ./runpod-llm.toml (the repository's) on top of it
    backend = "ollama"
    cloud = "SECURE"
    gpu = ["NVIDIA L40S", "NVIDIA A40"]
    ssh = true

    [pods.coder]
    backend = "vllm"
    model = "Qwen/Qwen3-Coder-30B-A3B-Instruct"

Keys are the long option names (`max-len` or `max_len`). Command-line options win over both files.
"""

from __future__ import annotations

import sys
from pathlib import Path

from .pod import PodError, state_dir

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

PROJECT_FILE = "runpod-llm.toml"


def paths(explicit: str | None = None) -> list[Path]:
    """Config files that exist, lowest precedence first; an explicit path replaces the lookup."""
    if explicit:
        if not Path(explicit).exists():
            raise PodError(f"config file {explicit} not found")
        return [Path(explicit)]
    return [p for p in (state_dir() / "config.toml", Path.cwd() / PROJECT_FILE) if p.exists()]


def options(name: str, explicit: str | None = None) -> dict:
    """Merged options for the pod `name`, keys normalised to argparse dests (max-len -> max_len)."""
    merged: dict = {}
    for path in paths(explicit):
        try:
            data = tomllib.loads(path.read_text())
        except tomllib.TOMLDecodeError as exc:
            raise PodError(f"{path}: {exc}") from exc
        pods = data.pop("pods", {})
        merged.update(data)
        merged.update(pods.get(name, {}))
    return {k.replace("-", "_"): v for k, v in merged.items()}
