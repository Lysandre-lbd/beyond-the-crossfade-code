"""Step 4 of the judge: free examples from real songs, and the evaluation pairs fixed once.

Any song gives labels for free: the 8 s before a cut lead to the 8 s after it.

    true      X = [t-8, t]        Y = [t, t+8]               -> a good continuation
    false 1   X = [t-8, t]        Y = 8 s of another song     -> test 1
    false 2   X = [t, t+8]        Y = [t-8, t]                -> test 2 (reversed order)
    false 3   X = [t-8, t]        Y = same song, >= 6 s after t -> test 3 (same X as the true pair)
    splice    test 2 with Y starting 0.5 s or 1 s after t

Cuts are t = 9, 11, ..., 19 s (and 21 s for previews of 30 s or more), so every X and Y is a window of the
2 s grid and no new MERT pass is needed.

Usage:
    python build_examples.py --windows ../work/judge/mert/windows --split ../work/judge/split.csv --out ../work/judge/pairs
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# ---- settings
WINDOW_S = 8.0               # length of X and of Y
FIRST_START_S = 1.0          # extract_mert.py grid
MIN_LATER_GAP_S = 6.0        # test 3 uses a window at least 6 s after t
SPLICE_GAPS_S = (0.5, 1.0)   # seconds skipped between X and Y in the splice control
SEEDS = {"validation": 2026, "test": 2027}   # one fixed seed per evaluation set


def read_starts(windows_dir, ids):
    """Window starts of every song, from the MERT files."""
    return {i: [float(s) for s in np.load(Path(windows_dir) / f"{i}.npz")["debuts_s"]]
            for i in ids if (Path(windows_dir) / f"{i}.npz").exists()}


def cuts_of(starts):
    """A cut needs a full window before it and one after it on the grid."""
    return [s for s in starts if s - WINDOW_S >= FIRST_START_S]


def true_pairs(starts_by_song):
    """All (song, cut): the training examples."""
    return [(song, t) for song, starts in starts_by_song.items() for t in cuts_of(starts)]


def pair_row(test, song, t, true_x, true_y, false_x, false_y):
    return {"test": test, "song_id": song, "cut_s": t,
            "true_x_id": true_x[0], "true_x_start_s": true_x[1], "true_y_id": true_y[0], "true_y_start_s": true_y[1],
            "false_x_id": false_x[0], "false_x_start_s": false_x[1], "false_y_id": false_y[0], "false_y_start_s": false_y[1]}


def pairs_for_cut(song, t, starts, all_windows, rng, shifted_starts):
    x, y = (song, t - WINDOW_S), (song, t)
    others = [w for w in all_windows if w[0] != song]
    rows = [pair_row("1_another_song", song, t, x, y, x, others[rng.integers(len(others))]),
            pair_row("2_reversed", song, t, x, y, y, x)]
    later = [s for s in starts if s >= t + MIN_LATER_GAP_S]
    if later:
        rows.append(pair_row("3_later_same_song", song, t, x, y, x, (song, later[rng.integers(len(later))])))
    for gap in SPLICE_GAPS_S:
        if t + gap in shifted_starts:
            y_shift = (song, t + gap)
            rows.append(pair_row(f"2_reversed_gap_{gap}s", song, t, x, y_shift, y_shift, x))
    return rows


def fixed_pairs(starts_by_song, shifted_by_song, seed):
    """The evaluation pairs, drawn once with a fixed seed so every model sees the same pairs."""
    rng = np.random.default_rng(seed)
    all_windows = [(song, s) for song, starts in starts_by_song.items() for s in starts]
    rows = []
    for song, starts in starts_by_song.items():
        for t in cuts_of(starts):
            rows += pairs_for_cut(song, t, starts, all_windows, rng, set(shifted_by_song.get(song, [])))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--windows", type=Path, required=True)
    parser.add_argument("--shifted", type=Path)
    parser.add_argument("--split", type=Path, required=True, help="CSV with columns id, split")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    split = pd.read_csv(args.split, dtype={"id": str})
    args.out.mkdir(parents=True, exist_ok=True)
    for part, seed in SEEDS.items():
        ids = split.id[split.split == part].tolist()
        starts = read_starts(args.windows, ids)
        shifted = read_starts(args.shifted, ids) if args.shifted else {}
        fixed_pairs(starts, shifted, seed).to_csv(args.out / f"pairs_{part}.csv", index=False)
    training = read_starts(args.windows, split.id[split.split == "training"].tolist())
    print(f"training examples: {len(true_pairs(training))}")


if __name__ == "__main__":
    main()
