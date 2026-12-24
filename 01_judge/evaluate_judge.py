"""Tests 1 to 3 and the splice control, for the judge and its three baselines.

Each test pairs a true continuation with a false one; a model succeeds on a pair when it scores the true
pair higher. A tie counts one half: the three baselines are symmetric, so they score 50 % on the
reversed-order test by construction.

    test 1  another song        X = [t-8, t], Y = 8 s of another song
    test 2  reversed order      (Y, X) instead of (X, Y)
    test 3  later, same song    same X, Y at least 6 s after t in the same song
    splice  test 2 with 0.5 s or 1 s of the song skipped between X and Y

Usage:
    python evaluate_judge.py --pairs ../work/judge/pairs/pairs_test.csv --windows ../work/judge/mert/windows \
        [--whole ../work/judge/mert/whole] [--shifted ../work/judge/mert/shifted] \
        [--judge <checkpoint.pt> ...] [--mfcc <mfcc folder>] --out ../work/judge/judge_tests.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from judge_model import VECTORS_PER_WINDOW, load_judge

# ---- settings
BOOTSTRAP_DRAWS = 1000      # resamplings of whole songs for the 95 % intervals
BOOTSTRAP_SEED = 2026       # seed of the resampling draws
WHOLE_STEP_S = 0.5          # whole-clip vectors are one per half second, from WHOLE_FIRST_S (extract_mert.py)
WHOLE_FIRST_S = 1.0
BATCH = 512                 # scoring batch; does not change any score
CHUNK = 1000                # pairs gathered at a time; does not change any score


class FeatureBank:
    """MERT vectors of every window, looked up by (song id, start in s)."""

    def __init__(self, windows_dir, shifted_dir=None, whole_dir=None, ids=None):
        self.windows, self.whole = {}, {}
        for folder in [windows_dir, shifted_dir]:
            if folder:
                self._read_windows(Path(folder), ids)
        if whole_dir:
            for path in Path(whole_dir).glob("[!.]*.npz"):
                if ids is None or path.stem in ids:
                    self.whole[path.stem] = np.load(path)["emb"]

    def _read_windows(self, folder, ids):
        for path in folder.glob("[!.]*.npz"):
            if ids is not None and path.stem not in ids:
                continue
            data = np.load(path)
            for start, vectors in zip(data["debuts_s"], data["emb"]):
                self.windows[(path.stem, round(float(start), 2))] = vectors

    def window(self, song_id, start, encoding="alone"):
        """16 x 768 vectors. 'alone': the window was encoded on its own. 'whole': the same seconds cut
        out of the whole-span encoding (the leak control)."""
        if encoding == "alone":
            return self.windows.get((str(song_id), round(float(start), 2)))
        vectors = self.whole.get(str(song_id))
        if vectors is None:
            return None
        first = int(round((start - WHOLE_FIRST_S) / WHOLE_STEP_S))
        chunk = vectors[first:first + VECTORS_PER_WINDOW]
        return chunk if first >= 0 and len(chunk) == VECTORS_PER_WINDOW else None


def gather(bank, pairs, encoding):
    """Stack the four windows of every pair; drop pairs with a missing window (and say how many)."""
    columns = ["true_x", "true_y", "false_x", "false_y"]
    stacks, keep = {c: [] for c in columns}, []
    for i, row in enumerate(pairs.itertuples()):
        found = [bank.window(getattr(row, f"{c}_id"), getattr(row, f"{c}_start_s"), encoding) for c in columns]
        if all(v is not None for v in found):
            keep.append(i)
            for c, v in zip(columns, found):
                stacks[c].append(v)
    arrays = {c: np.stack(v).astype(np.float32) if v else np.zeros((0, 16, 768), np.float32) for c, v in stacks.items()}
    return pairs.iloc[keep].reset_index(drop=True), arrays


@torch.no_grad()
def judge_scores(judge, x, y):
    out = [judge(torch.from_numpy(x[i:i + BATCH]), torch.from_numpy(y[i:i + BATCH])) for i in range(0, len(x), BATCH)]
    return torch.cat(out).numpy() if out else np.zeros(0)


def cosine_scores(x, y):
    """Baseline 1: cosine between the mean MERT vectors of X and of Y. Nothing is learned."""
    a, b = x.mean(1), y.mean(1)
    return (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))


def mfcc_scores(mfcc_x, mfcc_y):
    """Baseline 2: minus the distance between standardised mean MFCCs (a timbre distance)."""
    return -np.linalg.norm(mfcc_x - mfcc_y, axis=-1)


def standardise(mfcc_by_window):
    """z-score each coefficient over all windows of the split."""
    stacked = np.stack(list(mfcc_by_window.values())).astype(np.float64)
    mean, std = stacked.mean(0), stacked.std(0)
    return {key: (value - mean) / std for key, value in mfcc_by_window.items()}


def success(true_scores, false_scores):
    """1 when the true pair scores higher, 0.5 on a tie, 0 otherwise."""
    return (true_scores > false_scores) + 0.5 * (true_scores == false_scores)


def bootstrap_interval(per_pair, songs, rng):
    """95 % interval, resampling whole songs."""
    frame = pd.DataFrame({"song": songs, "ok": per_pair}).groupby("song").ok.agg(["sum", "count"])
    sums, counts = frame["sum"].to_numpy(), frame["count"].to_numpy()
    draws = rng.integers(0, len(frame), size=(BOOTSTRAP_DRAWS, len(frame)))
    rates = sums[draws].sum(1) / counts[draws].sum(1)
    return np.percentile(rates, [2.5, 97.5])


def summarise(model, pairs, per_pair, rng):
    rows = []
    for test, part in pairs.assign(ok=per_pair).groupby("test"):
        low, high = bootstrap_interval(part.ok.to_numpy(), part.song_id.to_numpy(), rng)
        rows.append({"model": model, "test": test, "pairs": len(part), "songs": part.song_id.nunique(),
                     "success": round(part.ok.mean(), 4), "ci_low": round(low, 4), "ci_high": round(high, 4)})
    return rows


def evaluate_model(name, score_fn, bank, pairs, encoding, rng):
    if encoding == "whole":
        # The whole-span encoding still hears the skipped seconds, so the splice control means nothing there.
        pairs = pairs[~pairs.test.str.contains("gap")]
    kept_parts, results = [], []
    for start in range(0, len(pairs), CHUNK):              # by chunks, to keep memory small
        kept, w = gather(bank, pairs.iloc[start:start + CHUNK], encoding)
        if len(kept):
            kept_parts.append(kept)
            results.append(success(score_fn(w["true_x"], w["true_y"]), score_fn(w["false_x"], w["false_y"])))
    if not kept_parts:
        return []
    return summarise(name, pd.concat(kept_parts, ignore_index=True), np.concatenate(results), rng)


def evaluate_mfcc(mfcc_by_window, pairs, rng):
    """mfcc_by_window: {(song id, start): 19 mean MFCCs}, standardised over the split."""
    z = standardise(mfcc_by_window)
    rows, values = [], {c: [] for c in ["true_x", "true_y", "false_x", "false_y"]}
    for i, row in enumerate(pairs.itertuples()):
        keys = {c: (str(getattr(row, f"{c}_id")), round(float(getattr(row, f"{c}_start_s")), 2)) for c in values}
        if all(k in z for k in keys.values()):
            rows.append(i)
            for c, k in keys.items():
                values[c].append(z[k])
    arrays = {c: np.stack(v) for c, v in values.items()}
    per_pair = success(mfcc_scores(arrays["true_x"], arrays["true_y"]), mfcc_scores(arrays["false_x"], arrays["false_y"]))
    return summarise("baseline_mfcc", pairs.iloc[rows].reset_index(drop=True), per_pair, rng)


def read_mfcc_folder(folder):
    """{(song id, start): 19 mean MFCCs} from the files of mfcc_baseline.py."""
    table = {}
    for path in Path(folder).glob("[!.]*.npz"):
        data = np.load(path)
        for start, values in zip(data["debuts_s"], data["emb"]):
            table[(path.stem, round(float(start), 2))] = values
    return table


def judge_name(metadata):
    return {"juge_asym_seul": "judge_asymmetric", "juge_sym_seul": "judge_symmetric",
            "juge_asym_entier": "judge_asymmetric_whole_clip_leak"}.get(metadata["run"]["nom"], metadata["run"]["nom"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--windows", type=Path, required=True)
    parser.add_argument("--shifted", type=Path)
    parser.add_argument("--whole", type=Path)
    parser.add_argument("--judge", type=Path, nargs="*", default=[])
    parser.add_argument("--mfcc", type=Path, help="folder written by mfcc_baseline.py")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    pairs = pd.read_csv(args.pairs, dtype={c: str for c in ["song_id", "true_x_id", "true_y_id", "false_x_id", "false_y_id"]})
    bank = FeatureBank(args.windows, args.shifted, args.whole)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    rows = evaluate_model("baseline_cosine", cosine_scores, bank, pairs, "alone", rng)
    if args.mfcc:
        rows += evaluate_mfcc(read_mfcc_folder(args.mfcc), pairs, rng)
    for checkpoint in args.judge:
        judge, metadata = load_judge(checkpoint)
        encoding = "whole" if metadata["run"]["encodage"] == "entier" else "alone"
        rows += evaluate_model(judge_name(metadata), lambda x, y: judge_scores(judge, x, y), bank, pairs, encoding, rng)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
