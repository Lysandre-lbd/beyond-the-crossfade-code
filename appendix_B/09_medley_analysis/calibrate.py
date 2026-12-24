"""Calibration on the records alone: what score must a match reach not to be chance?

Words (alignment of two transcriptions, 2 points per common word), two thresholds:
  - which song: the best score between two different songs, plus 2 (one more matched word);
  - which place of the song: what the song reaches against itself with its words in random order (20 draws, fixed seed), plus 2.
    With very repeated lyrics, between the two thresholds the song is recognised but the place stays ambiguous.
  The positive control is a record's voice transcription against its mix transcription.
Accompaniment: each record is searched in the two others; the 99th percentile of the best scores is the "which song" threshold.

    python calibrate.py <medley folder>      →  analysis/calibration_words.json, analysis/calibration_accompaniment.json
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from accompaniment_map import STEP_BEATS, WINDOW_BEATS, beat_profile, best_match  # noqa
from common import Medley, smith_waterman  # noqa

SEED = 102
SHUFFLES = 20
ONE_MORE_WORD = 2  # a threshold sits one matched word above the best negative control
ACCOMPANIMENT_PERCENTILE = 99


def calibrate_words(M):
    rng = np.random.default_rng(SEED)
    voice = {n: [w[0] for w in M.words(n, "voice")] for n in M.records}
    mix = {n: [w[0] for w in M.words(n, "mix")] for n in M.records}
    res = dict(
        words={n: len(voice[n]) for n in M.records},
        positive={},
        negative_between_records={},
        negative_shuffled={},
    )
    for n in M.records:  # a song against itself: what a true match looks like
        s, pairs, *_ = smith_waterman(voice[n], mix[n])
        res["positive"][n] = dict(
            score=s,
            matched_words=len(pairs),
            share_of_voice=round(len(pairs) / len(voice[n]), 2),
            share_of_mix=round(len(pairs) / len(mix[n]), 2),
        )
    between = []
    itself = {}
    for a in M.records:  # two different songs: the best chance match
        for b in M.records:
            if a == b:
                continue
            s, pairs, *_ = smith_waterman(voice[a], voice[b])
            res["negative_between_records"][f"{a} in {b}"] = dict(score=s, matched_words=len(pairs))
            between.append(s)
    for a in M.records:  # the same words in disorder
        for b in M.records:
            sc = []
            for _ in range(SHUFFLES):
                sc.append(smith_waterman(voice[a], list(rng.permutation(voice[b])))[0])
            res["negative_shuffled"][f"{a} in {b} shuffled"] = dict(
                max=float(max(sc)), median=float(np.median(sc))
            )
            if a == b:
                itself[a] = float(max(sc))
            else:
                between.append(max(sc))
    res["best_score_between_songs"] = float(max(between))
    res["threshold_which_song"] = float(max(between) + ONE_MORE_WORD)
    res["threshold_which_place"] = {
        a: float(max(v, max(between)) + ONE_MORE_WORD) for a, v in itself.items()
    }
    res["control_passes"] = bool(
        all(
            v["score"] > 3 * max(res["threshold_which_place"].values())
            for v in res["positive"].values()
        )
    )
    M.write(res, "calibration_words.json")
    print(
        f"words: best score between songs {max(between):.0f} -> threshold 'which song' {res['threshold_which_song']:.0f}; 'which place' {res['threshold_which_place']}; "
        f"positive control {'passes' if res['control_passes'] else 'FAILS'}"
    )


def calibrate_accompaniment(M):
    P = {r: M.descriptors(r) for r in M.records}
    res = {}
    every = []
    for x in M.records:
        _, Cx = beat_profile(P[x])
        for y in M.records:
            if y == x:
                continue
            v = best_match(Cx, P[y])[0]
            res[f"{x} searched in {y}"] = dict(
                windows=int(len(v)),
                median=round(float(np.median(v)), 3),
                p95=round(float(np.percentile(v, 95)), 3),
                max=round(float(v.max()), 3),
            )
            every += list(v)
    threshold = float(np.percentile(every, ACCOMPANIMENT_PERCENTILE))
    M.write(
        dict(
            window_beats=WINDOW_BEATS,
            step_beats=STEP_BEATS,
            negatives=res,
            threshold_which_song=round(threshold, 3),
            max_negative=round(float(np.max(every)), 3),
        ),
        "calibration_accompaniment.json",
    )
    print(
        "accompaniment: threshold 'which song' (99th percentile of the negatives):",
        round(threshold, 3),
        "; highest negative:",
        round(float(np.max(every)), 3),
    )


if __name__ == "__main__":
    medley = Medley(sys.argv[1])
    calibrate_words(medley)
    calibrate_accompaniment(medley)
