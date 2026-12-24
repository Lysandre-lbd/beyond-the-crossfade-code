"""Variant A at the arrival in B: the band retreats before B.

Over the last 2 beats before B's first beat, A's drums stop and the loop of B's first bar loses its bass (its "other" stem goes
on). Everything else is the full system (06_full_system), unchanged.

    python band_retreats.py prepare <songs dir> <A> <B> <pair dir> --exit S --arrival S [--seeds 1 | --seeds 11,12] [--seed0 N]
                                    [--beats 2] [--drums-only]
    then, as for any pair folder:
    python ../../06_full_system/run_pair.py generate <pair dir> --sa3 <MLX port dir> [--model adapter.safetensors]
    python ../../06_full_system/run_pair.py assemble <songs dir> <pair dir> --arm pre|lora --A <A> --B <B>
"""

import argparse
import contextlib
import copy
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "06_full_system"), str(ROOT / "10_choosing"), str(ROOT / "11_selection")]
import skeleton  # noqa
from audio import SR  # noqa

RETREAT_BEATS = 2  # beats before B's first beat where the band is silent
RETREAT_BASS_TOO = True  # the bass of B's loop retreats with A's drums
RETREAT_EDGE_S = 0.005  # 5 ms fade where the loop loses its bass


def grid_with_retreat(recipe_grid, beats, A, B, tA, tB, n, qS, mA, mB, k, settings):
    """The full system's zone grid, then A's drums switched off over the last `beats` quarter-beats before B's first beat (qS).
    The per-beat states become a gain with 5 ms edges in the full system's render, like every other state.
    recipe_grid: the full system's grid function (06_full_system/skeleton.py); the arguments from A on are its own.
    """
    grid, why = recipe_grid(A, B, tA, tB, n, qS, mA, mB, k, settings)
    if grid is None:
        return grid, why
    grid["M"]["A_drums"][qS - beats : qS] = 0
    return grid, None


def without_bass(B):
    """B with a silent bass stem (the object is copied, the song is not changed)."""
    silent = copy.copy(B)
    silent.stems = dict(B.stems, bass=np.zeros_like(B.stems["bass"]))
    return silent


def loop_with_retreat(recipe_loop, beats, B, info, kq, qS, loop):
    """The full system's loop of B's first bar (bass + other), crossed over 5 ms to the same loop without the bass, from `beats`
    quarter-beats before B's first beat to the end. Both loops are stretched by the full system, so they stay aligned.
    """
    full, q0 = recipe_loop(B, info, kq, qS, loop)
    if full is None:
        return full, q0
    no_bass, _ = recipe_loop(without_bass(B), info, kq, qS, loop)
    i = int(round(skeleton.beat_time(np.asarray(info["Z_s"], float), qS - beats) * SR))
    f = int(RETREAT_EDGE_S * SR)
    w = np.ones(len(full), np.float32)
    w[i:] = 0
    w[max(0, i - f) : i] = np.linspace(1, 0, i - max(0, i - f))
    return (full * w[:, None] + no_bass * (1 - w)[:, None]).astype(np.float32), q0


@contextlib.contextmanager
def band_retreat(beats=RETREAT_BEATS, bass_too=RETREAT_BASS_TOO):
    """Inside this block, every skeleton built by 06_full_system has the retreat. The full system is restored on exit."""
    recipe_grid, recipe_loop = skeleton.grid_n, skeleton.loop_first_bar_of_b
    skeleton.grid_n = lambda *a: grid_with_retreat(recipe_grid, beats, *a)
    if bass_too:
        skeleton.loop_first_bar_of_b = lambda *a: loop_with_retreat(recipe_loop, beats, *a)
    try:
        yield
    finally:
        skeleton.grid_n, skeleton.loop_first_bar_of_b = recipe_grid, recipe_loop


def prepare(a):
    """The full system's preparation (skeleton, guide, tasks) with the retreat in the skeleton; the variant is written in places.json."""
    import run_pair

    with band_retreat(a.beats, not a.drums_only):
        code = run_pair.prepare(a)
    places = Path(a.pair_dir) / "places.json"
    if places.exists():
        log = json.load(open(places))
        log["variant"] = dict(
            name="band retreats before B", beats=a.beats, bass_too=not a.drums_only
        )
        skeleton.write_json(log, places)
    return code


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("songs")
    p.add_argument("A")
    p.add_argument("B")
    p.add_argument("pair_dir")
    p.add_argument("--exit", type=float, required=True, help="exit of A (s)")
    p.add_argument("--arrival", type=float, required=True, help="arrival in B (s)")
    p.add_argument("--seeds", default="1")
    p.add_argument("--seed0", type=int)
    p.add_argument("--beats", type=int, default=RETREAT_BEATS)
    p.add_argument("--drums-only", action="store_true", help="the bass of B's loop stays")
    a = ap.parse_args()
    a.choice = None
    return prepare(a)


if __name__ == "__main__":
    sys.exit(main())
