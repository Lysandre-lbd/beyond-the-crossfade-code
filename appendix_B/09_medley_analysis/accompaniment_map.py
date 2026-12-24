"""The map of the medley by its accompaniment: window by window, which record do the bass and the other instruments sound like?

For each window of 32 beats of the medley, the best window of each record over all positions, the 12 transpositions and three
beat levels (in case the beat tracker does not count the medley and the record at the same level). The score is the mean cosine
of the 12-note profiles, beat by beat. A window is given to a record when its score is above the threshold of calibrate.py.
Limit: the map is blind to a heavily rearranged song.

    python accompaniment_map.py <medley folder>      →  analysis/accompaniment_map.json
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import Medley  # noqa

# ---- settings
WINDOW_BEATS = 32  # 8 bars of 4 beats
STEP_BEATS = 8
BEAT_LEVELS = (1, 2, 0.5)  # the record read at the beat, the half beat, two beats


def beat_grid(beats, level):
    if level == 2:
        return np.sort(np.concatenate([beats, (beats[:-1] + beats[1:]) / 2]))
    if level == 0.5:
        return beats[::2]
    return beats


def beat_profile(P, level=1):
    """12-note profile per beat of a file: (beat times, (12, beats) array, centred per note and of unit length per beat)."""
    t = P["t_chroma"]
    C = P["chroma"]
    g = beat_grid(P["bt_beats"], level)
    out = np.zeros((12, len(g) - 1), np.float32)
    idx = np.searchsorted(t, g)
    for k in range(len(g) - 1):
        a, b = idx[k], max(idx[k + 1], idx[k] + 1)
        out[:, k] = np.median(C[:, a:b], axis=1) if a < C.shape[1] else 0
    out = out - out.mean(1, keepdims=True)
    out /= np.linalg.norm(out, axis=0, keepdims=True) + 1e-9
    return g[:-1], out


def diagonal_means(S, w):
    """Mean of S along its diagonals of length w: (n-w+1, m-w+1)."""
    n, m = S.shape
    D = np.zeros((n + 1, m + 1), np.float32)
    for i in range(1, n + 1):
        D[i, 1:] = S[i - 1] + D[i - 1, :-1]
    return (D[w:, w:] - D[:-w, :-w]) / w


def best_match(Cm, record, w=WINDOW_BEATS, step=STEP_BEATS):
    """For each window of the target (every `step` beats): the best (score, time in the record, transposition, beat level)."""
    n = (Cm.shape[1] - w) // step + 1
    best = np.full(n, -1.0)
    where = np.zeros(n)
    transposition = np.zeros(n, int)
    level_of = np.ones(n)
    if n <= 0:
        return best, where, transposition, level_of
    for level in BEAT_LEVELS:
        g, Co = beat_profile(record, level)
        if Co.shape[1] <= w:
            continue
        for r in range(12):
            S = Cm.T @ np.roll(Co, r, axis=0)
            D = diagonal_means(S, w)[::step]
            j = D.argmax(1)
            v = D[np.arange(len(j)), j]
            m = v[:n] > best
            best[m] = v[:n][m]
            where[m] = g[j[:n][m]]
            transposition[m] = r if r <= 6 else r - 12
            level_of[m] = level
    return best, where, transposition, level_of


def main(folder):
    M = Medley(folder)
    threshold = M.read("calibration_accompaniment.json")["threshold_which_song"]
    gm, Cm = beat_profile(M.descriptors(M.name))
    R = {r: best_match(Cm, M.descriptors(r)) for r in M.records}
    n = len(R[M.records[0]][0])
    windows = []
    for k in range(n):
        sc = {r: float(R[r][0][k]) for r in M.records}
        order = sorted(sc, key=lambda r: -sc[r])
        first, second = order[0], order[1]
        windows.append(
            dict(
                m0=round(float(gm[k * STEP_BEATS]), 2),
                m1=round(float(gm[min(k * STEP_BEATS + WINDOW_BEATS, len(gm) - 1)]), 2),
                record=first if sc[first] >= threshold else None,
                score=round(sc[first], 3),
                margin=round(sc[first] - sc[second], 3),
                record_s=round(float(R[first][1][k]), 1),
                transposition=int(R[first][2][k]),
                beat_level=float(R[first][3][k]),
                scores={r: round(sc[r], 3) for r in M.records},
            )
        )
    M.write(
        dict(
            medley=M.name,
            threshold=threshold,
            window_beats=WINDOW_BEATS,
            step_beats=STEP_BEATS,
            windows=windows,
        ),
        "accompaniment_map.json",
    )
    print(f"{M.name}: {n} windows of {WINDOW_BEATS} beats; threshold {threshold}")
    for f in windows:
        print(
            f" {f['m0']:6.1f}-{f['m1']:6.1f}  {(f['record'] or '-'):20s} {f['score']:.2f}  {f['margin']:+.2f}   {f['record_s']:6.1f}   {f['transposition']:+d}   {f['beat_level']}   {f['scores']}"
        )


if __name__ == "__main__":
    main(sys.argv[1])
