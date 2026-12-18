"""Load cached CLIP transition features with demonstration-level split integrity."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import numpy as np

@dataclass
class LatentTransitions:
    observations: np.ndarray
    actions: np.ndarray
    next_observations: np.ndarray

def load_clip_transitions(path: str | Path, split: str) -> LatentTransitions:
    if split not in {"train", "valid"}: raise ValueError("split must be 'train' or 'valid'")
    path = Path(path)
    if not path.is_file(): raise FileNotFoundError(f"Transition cache not found: {path}")
    with np.load(path, allow_pickle=False) as data:
        keys = [f"{split}_{suffix}" for suffix in ("obs", "next_obs", "actions")]
        missing = [key for key in keys if key not in data]
        if missing: raise KeyError(f"Cache missing {missing}. Run scripts/extract_clip_transitions.py first.")
        obs, nxt, act = (np.asarray(data[k], dtype=np.float32) for k in keys)
    if obs.ndim != 2 or nxt.shape != obs.shape or act.ndim != 2 or len(obs) != len(act):
        raise ValueError(f"Invalid transition shapes: obs={obs.shape}, actions={act.shape}, next={nxt.shape}")
    if not all(np.isfinite(x).all() for x in (obs, act, nxt)): raise ValueError("Non-finite transition cache values")
    return LatentTransitions(obs, act, nxt)
