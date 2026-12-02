from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path | None = None) -> dict:
    """Load project configuration from YAML. Defaults to configs/project.yaml."""
    p = Path(path) if path else ROOT / "configs" / "project.yaml"
    if not p.exists():
        raise FileNotFoundError(
            f"Config file not found: {p}. Expected at {ROOT / 'configs' / 'project.yaml'}."
        )
    cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"Config file {p} did not parse to a dict (got {type(cfg).__name__}).")
    return cfg


def pick_device(pref: str | None = None):
    """Determine the best available device: CUDA > MPS > CPU.

    Shared utility so inference/evaluation code doesn't need to import training scripts.
    """
    if pref and pref != "auto":
        return int(pref) if pref.isdigit() else pref
    import torch
    if torch.cuda.is_available():
        return 0
    mps = getattr(torch.backends, "mps", None)
    return "mps" if mps and mps.is_available() else "cpu"
