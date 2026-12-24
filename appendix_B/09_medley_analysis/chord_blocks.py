"""Which chords does the band play, block by block?

For each block of 4 bars of the medley (bass + other), the most alike window of 4 bars in each record (cosine of the 12-note
profile bar by bar, no transposition); the control is the 95th percentile of all the windows of the same record.
Reading rule:
  "<record>"  if the best record reaches 0.80 and beats the second by 0.15 or more;
  "shared"    if two records reach 0.80;      "none"  otherwise;
  "free"      where a bar is shorter than 1.9 s or longer than 3.3 s (free pulse; limits set for this medley, 91 to 97 bpm).

    python chord_blocks.py <medley folder>      →  analysis/chord_blocks.json   (bar profiles cached in descriptors/<name>_bar_chroma.npz)
"""

import sys
from pathlib import Path

import librosa
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bar_grid import NOTES  # noqa
from common import SR, Medley  # noqa

# ---- settings
BLOCK_BARS = 4
MIN_BAR_GAP = 0.5  # two bar starts closer than half the median bar are one
FREE_BAR_S = (1.9, 3.3)  # outside this length a bar is not a bar: the block is "free"
ALIKE = 0.80  # cosine from which a block is read as a record's chords
LEAD = 0.15  # lead over the second record to name one record


def bar_starts(M, name):
    d = M.descriptors(name)["bt_downbeats"]
    m = float(np.median(np.diff(d)))
    out = []
    for t in d:
        if not out or t - out[-1] > MIN_BAR_GAP * m:
            out.append(float(t))
    return np.array(out)


def bar_chroma(y, bars):
    """12-note profile of each bar (median over the bar, mean removed), on the harmonic part of the signal."""
    y22 = librosa.resample(y, orig_sr=SR, target_sr=22050)
    Cq = librosa.feature.chroma_cqt(
        y=librosa.effects.harmonic(y22, margin=2.0), sr=22050, hop_length=2048, bins_per_octave=36
    )
    t = np.arange(Cq.shape[1]) * 2048 / 22050
    out = []
    for a, b in zip(bars[:-1], bars[1:]):
        k = (t >= a) & (t < b)
        v = np.median(Cq[:, k], 1) if k.any() else np.zeros(12)
        out.append(v - v.mean())
    return np.array(out)


def bars_and_chroma(M, name):
    """(bar starts, bar profiles) of the accompaniment of one file, computed once."""
    f = M.folder / "descriptors" / f"{name}_bar_chroma.npz"
    if f.exists():
        z = np.load(f)
        return z["t"], z["c"]
    t = bar_starts(M, name)
    c = bar_chroma(sum(M.stem(name, p, mono=False) for p in ("bass", "other")).mean(1), t)
    np.savez(f, t=t, c=c)
    return t, c


def unit(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-9)


def reading(block, records):
    v = sorted(((block[x]["cos"], x) for x in records), reverse=True)
    if block["free"]:
        return "free"
    if v[1][0] >= ALIKE:
        return "shared"
    return v[0][1] if v[0][0] >= ALIKE and v[0][0] - v[1][0] >= LEAD else "none"


def main(folder):
    M = Medley(folder)
    L = BLOCK_BARS
    tm, cm = bars_and_chroma(M, M.name)
    D = {x: bars_and_chroma(M, x) for x in M.records}
    blocks = []
    for i in range(0, len(tm) - 1 - L, L):
        d = np.diff(tm[i : i + L + 1])
        b = dict(
            t0=round(float(tm[i]), 2),
            t1=round(float(tm[i + L]), 2),
            notes=[NOTES[k] for k in cm[i : i + L].argmax(1)],
            free=bool((d < FREE_BAR_S[0]).any() or (d > FREE_BAR_S[1]).any()),
        )
        for name, (t, c) in D.items():
            S = unit(cm[i : i + L]) @ unit(c).T
            profile = np.array(
                [np.mean([S[k, j + k] for k in range(L)]) for j in range(len(t) - 1 - L)]
            )
            j = int(profile.argmax())
            b[name] = dict(
                cos=round(float(profile[j]), 2),
                at_s=round(float(t[j]), 1),
                p95=round(float(np.percentile(profile, 95)), 2),
            )
        b["reading"] = reading(b, M.records)
        blocks.append(b)
        print(
            f"{b['t0']:6.1f}-{b['t1']:6.1f}  "
            + "  ".join(f"{x[:5]} {b[x]['cos']:5.2f}@{b[x]['at_s']:5.1f}" for x in M.records)
            + f"  {' '.join(b['notes']):22s} {b['reading']}",
            flush=True,
        )
    M.write(dict(blocks=blocks), "chord_blocks.json")


if __name__ == "__main__":
    main(sys.argv[1])
