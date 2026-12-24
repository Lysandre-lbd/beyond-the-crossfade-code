"""Duplicates among the renders of one system at one exit: a render is a duplicate when its zone correlates at 0.94 or more
with the zone of an earlier seed of the same pair, same exit, same system.
"""

import sys
from pathlib import Path

import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gates import DUPLICATE_CORR, log_mel, mel_corr  # noqa


def duplicates_of(renders):
    """renders: list of dicts with `seed`, `file`, `zone_start_s`, `zone_end_s`, in seed order.
    Returns {str(seed): seed of the first earlier render it duplicates, or None}."""
    seen, out = [], {}
    for r in renders:
        y, _ = sf.read(r["file"], dtype="float32", always_2d=True)
        m = log_mel(y, r["zone_start_s"], r["zone_end_s"])
        hits = [seed for seed, m2 in seen if mel_corr(m, m2) >= DUPLICATE_CORR]
        out[str(r["seed"])] = hits[0] if hits else None
        seen.append((r["seed"], m))
    return out
