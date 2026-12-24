"""Step 5 of the judge: contrastive training (InfoNCE) of the two encoders.

For each true pair of a batch of 128, the judge must give the best score to the true Y among: the Y of the
other songs of the batch, the reversed pair, and a later passage of the same song. It is a multiple-choice
question trained with cross-entropy. Y windows of other cuts of the SAME song are removed from the
candidates, because they might be good continuations too.

The checkpoint is read back by `judge_model.load_judge`.

Usage:
    python train_judge.py --windows ../work/judge/mert/windows --split ../work/judge/split.csv \
        --validation-pairs ../work/judge/pairs/pairs_validation.csv --out ../work/judge/judge.pt [--symmetric] [--whole <whole folder>]
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from evaluate_judge import WHOLE_FIRST_S, WHOLE_STEP_S, FeatureBank, gather, judge_scores, success
from judge_model import DROPOUT, HEADS, LAYERS, MODEL_DIM, VECTORS_PER_WINDOW, PrecedenceJudge, to_original_name

# ---- settings
BATCH = 128
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 0.01
SEED = 2026
PATIENCE = 6              # stop after 6 epochs without progress on validation
MAX_EPOCHS = 100          # upper bound; PATIENCE normally stops the run before
WINDOW_S = 8.0
MIN_LATER_GAP_S = 6.0     # same rule as test 3
SELECTION_TESTS = ("1_another_song", "2_reversed", "3_later_same_song")   # the best epoch has the best mean of tests 1-3


def load_training_windows(windows_dir, song_ids, whole_dir=None):
    """{song: (starts, vectors)} for the training songs. With whole_dir, the same windows are cut out of
    the whole-span encoding instead (the leak control)."""
    songs = {}
    for song in song_ids:
        path = Path(windows_dir) / f"{song}.npz"
        if not path.exists() or (whole_dir and not (Path(whole_dir) / f"{song}.npz").exists()):
            continue
        data = np.load(path)
        starts = [round(float(s), 2) for s in data["debuts_s"]]
        vectors = data["emb"]
        if whole_dir:
            whole = np.load(Path(whole_dir) / f"{song}.npz")["emb"]
            first = [int(round((s - WHOLE_FIRST_S) / WHOLE_STEP_S)) for s in starts]
            vectors = np.stack([whole[f:f + VECTORS_PER_WINDOW] for f in first])
        songs[song] = (starts, torch.from_numpy(vectors))
    return songs


def training_examples(songs):
    """(song, index of X, index of Y, index of a later Y or -1) for every cut of every song."""
    examples = []
    for song, (starts, _) in songs.items():
        position = {s: k for k, s in enumerate(starts)}
        for t in starts:
            if t - WINDOW_S in position:
                later = [position[s] for s in starts if s >= t + MIN_LATER_GAP_S]
                examples.append((song, position[t - WINDOW_S], position[t], later))
    return examples


def make_batch(songs, examples, rng):
    names = [e[0] for e in examples]
    x = torch.stack([songs[s][1][ix] for s, ix, _, _ in examples]).float()
    y = torch.stack([songs[s][1][iy] for s, _, iy, _ in examples]).float()
    has_later = torch.tensor([len(later) > 0 for *_, later in examples])
    later = torch.stack([songs[s][1][later[rng.integers(len(later))]] if later else songs[s][1][iy]
                         for s, _, iy, later in examples]).float()
    same_song = torch.tensor([[a == b for b in names] for a in names])
    return x, y, later, has_later, same_song


def contrastive_loss(judge, x, y, later, has_later, same_song):
    """InfoNCE over: every Y of the batch (other cuts of the same song masked), the reversed pair, a later Y."""
    a, b = judge.encode_before(x), judge.encode_after(y)
    batch_scores = judge.compare(a, b, all_pairs=True)                       # (B, B), true pairs on the diagonal
    masked = same_song & ~torch.eye(len(x), dtype=torch.bool)
    batch_scores = batch_scores.masked_fill(masked, float("-inf"))
    reversed_scores = judge.compare(judge.encode_before(y), judge.encode_after(x))            # (B,)
    later_scores = judge.compare(a, judge.encode_after(later)).masked_fill(~has_later, float("-inf"))
    logits = torch.cat([batch_scores, reversed_scores[:, None], later_scores[:, None]], dim=1)
    return F.cross_entropy(logits, torch.arange(len(x)))


def validation_rates(judge, bank, pairs, encoding):
    judge.eval()
    rates = {}
    for test in SELECTION_TESTS:
        kept, w = gather(bank, pairs[pairs.test == test], encoding)
        ok = success(judge_scores(judge, w["true_x"], w["true_y"]), judge_scores(judge, w["false_x"], w["false_y"]))
        rates[test] = float(ok.mean())
    judge.train()
    return rates


def save_checkpoint(judge, path, name, symmetric, epoch, encoding):
    """The checkpoint: parameter names, run, best epoch, settings."""
    state = {to_original_name(k): v.detach().cpu() for k, v in judge.state_dict().items()}
    settings = {"DIM": MODEL_DIM, "COUCHES": LAYERS, "TETES": HEADS, "ABANDON": DROPOUT, "LOT": BATCH,
                "TAUX": LEARNING_RATE, "DECROISSANCE": WEIGHT_DECAY, "GRAINE": SEED}
    torch.save({"etat": state, "essai": {"nom": name, "symetrique": symmetric, "encodage": "entier" if encoding == "whole" else "seul"},
                "epoque": epoch, "reglages": settings}, path)


def train(songs, bank, validation_pairs, out, symmetric, history_path, encoding="alone"):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    judge = PrecedenceJudge(symmetric)
    optimiser = torch.optim.AdamW(judge.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    examples = training_examples(songs)
    best, best_epoch, history, start = -1.0, 0, [], time.time()
    for epoch in range(1, MAX_EPOCHS + 1):
        order = rng.permutation(len(examples))
        losses = []
        for i in range(0, len(order) - BATCH + 1, BATCH):           # last incomplete batch dropped
            loss = contrastive_loss(judge, *make_batch(songs, [examples[k] for k in order[i:i + BATCH]], rng))
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            losses.append(loss.item())
        rates = validation_rates(judge, bank, validation_pairs, encoding)
        mean = float(np.mean(list(rates.values())))
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), **rates, "mean": mean,
                        "minutes": (time.time() - start) / 60})
        print(history[-1], flush=True)
        if mean > best:
            best, best_epoch = mean, epoch
            save_checkpoint(judge, out, out.stem, symmetric, epoch, encoding)
        elif epoch - best_epoch >= PATIENCE:
            break
    pd.DataFrame(history).to_csv(history_path, index=False)
    return best_epoch, best


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--windows", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--validation-pairs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--symmetric", action="store_true")
    parser.add_argument("--whole", type=Path, help="whole-span folder: train the leak control on it")
    args = parser.parse_args()
    split = pd.read_csv(args.split, dtype={"id": str})
    encoding = "whole" if args.whole else "alone"
    songs = load_training_windows(args.windows, split.id[split.split == "training"], args.whole)
    pairs = pd.read_csv(args.validation_pairs, dtype={c: str for c in ["song_id", "true_x_id", "true_y_id", "false_x_id", "false_y_id"]})
    bank = FeatureBank(args.windows, whole_dir=args.whole, ids=set(split.id[split.split == "validation"]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    epoch, rate = train(songs, bank, pairs, args.out, args.symmetric, args.out.with_suffix(".history.csv"), encoding)
    print(f"best epoch {epoch}, validation mean of tests 1-3: {rate:.4f}")


if __name__ == "__main__":
    main()
