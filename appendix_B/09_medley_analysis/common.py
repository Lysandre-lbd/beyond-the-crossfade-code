"""Shared tools of the medley analysis: where the files are, words and their alignment, pitch per word, robust line fit.

A medley folder holds one concert medley and the studio records of its songs (names.json, wav/, stems/: see the README).
The scripts add descriptors/<name>.npz (prepare.py), words/<name>_voice.json and <name>_mix.json (transcribe.py), and
analysis/ (every table of this step).
"""

import json
import re
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 44100
STEMS = ("vocals", "drums", "bass", "other")

# ---- settings
# word alignment: 2 points per common word, −1 per wrong or skipped word
MATCH, MISMATCH, GAP = (2.0, -1.0, -1.0)
MAX_RUNS = 60  # at most 60 local alignments of the medley against one record
# the voice pitch is trusted where two independent trackers agree within 50 cents
TRACKERS_AGREE_CENTS = 50.0
MIN_PITCH_FRAMES = 3  # a word has a pitch if at least 3 trusted frames fall inside it
# spoken and sung variants counted as the same word
_SAME_WORD = {
    "cause": "because",
    "cuz": "because",
    "wanna": "want",
    "gonna": "going",
    "gotta": "got",
    "ya": "you",
    "yeah": "yeah",
    "oh": "oh",
    "ooh": "oh",
    "oooh": "oh",
    "ohh": "oh",
    "til": "until",
    "till": "until",
}


class Medley:
    """The files of one medley folder."""

    def __init__(self, folder):
        self.folder = Path(folder)
        names = json.load(open(self.folder / "names.json"))
        self.name = names["medley"]
        self.records = tuple(names["records"])
        self.analysis = self.folder / "analysis"
        self.analysis.mkdir(exist_ok=True)

    def stem(self, name, stem, mono=True):
        y, sr = sf.read(
            self.folder / "stems" / name / f"{stem}.flac", dtype="float32", always_2d=True
        )
        assert sr == SR
        return y.mean(1) if mono else y

    def descriptors(self, name):
        return dict(np.load(self.folder / "descriptors" / f"{name}.npz"))

    def words(self, name, source="voice"):
        """[(normalised word, start, end, probability, raw word)], empty words removed."""
        out = []
        for w, a, b, p in json.load(open(self.folder / "words" / f"{name}_{source}.json"))["words"]:
            n = normalise(w)
            if n:
                out.append((n, float(a), float(b), float(p), w))
        return out

    def segments(self, name, source="voice"):
        """The sung phrases of the transcription: [[start, end, ...]]."""
        return json.load(open(self.folder / "words" / f"{name}_{source}.json"))["segments"]

    def read(self, table):
        return json.load(open(self.analysis / table))

    def write(self, obj, table):
        """Write a table to analysis/ (numpy numbers are converted)."""
        json.dump(
            obj,
            open(self.analysis / table, "w"),
            ensure_ascii=False,
            indent=1,
            default=lambda o: o.item() if hasattr(o, "item") else str(o),
        )


def normalise(word):
    w = re.sub(r"[^a-z0-9']", "", word.lower()).replace("'", "")
    return _SAME_WORD.get(w, w)


# ---- word alignment


def smith_waterman(a, b, forbidden=None):
    """Local alignment (Smith-Waterman) of two word lists. Returns (score, [(i, j)] of the identical matched words, i0, i1, j0, j1).
    forbidden: indices of a that may not be matched any more (already taken by an earlier alignment).
    """
    n, m = len(a), len(b)
    H = np.zeros((n + 1, m + 1), np.float32)
    T = np.zeros((n + 1, m + 1), np.int8)  # 1 diagonal, 2 up (skip in b), 3 left (skip in a)
    b_arr = np.array(b, dtype=object)
    for i in range(1, n + 1):
        if forbidden is not None and (i - 1) in forbidden:
            continue
        eq = b_arr == a[i - 1]
        diag = H[i - 1, :-1] + np.where(eq, MATCH, MISMATCH)
        up = H[i - 1, 1:] + GAP
        row = np.maximum(0.0, np.maximum(diag, up))
        tr = np.where(row == 0, 0, np.where(diag >= up, 1, 2)).astype(np.int8)
        hrow = H[i]  # horizontal skips need a sequential pass
        for j in range(1, m + 1):
            v = row[j - 1]
            t = tr[j - 1]
            g = hrow[j - 1] + GAP
            if g > v:
                v = g
                t = 3
            hrow[j] = v
            T[i, j] = t
    i, j = np.unravel_index(int(np.argmax(H)), H.shape)
    score = float(H[i, j])
    i1, j1 = i, j
    pairs = []
    while i > 0 and j > 0 and H[i, j] > 0:
        t = T[i, j]
        if t == 1:
            if a[i - 1] == b[j - 1]:
                pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif t == 2:
            i -= 1
        elif t == 3:
            j -= 1
        else:
            break
    pairs.reverse()
    return score, pairs, i, i1, j, j1


def all_alignments(a, b, threshold, most=MAX_RUNS):
    """Every local alignment of a (medley) in b (record) scoring above the threshold, without using a word of a twice."""
    taken = set()
    out = []
    for _ in range(most):
        s, pairs, i0, i1, j0, j1 = smith_waterman(a, b, forbidden=taken)
        if s <= threshold or not pairs:
            break
        out.append(dict(score=s, pairs=pairs, i0=i0, i1=i1, j0=j0, j1=j1))
        taken.update(range(i0, i1))
    return sorted(out, key=lambda x: x["i0"])


# ---- pitch


def trusted_pitch(P, agree_cents=TRACKERS_AGREE_CENTS):
    """Voice pitch where the two trackers (pYIN, Melodia) agree: (times, frequency or nan)."""
    f1, f2 = P["f0_pyin"], P["f0_melodia"]
    ok = ~np.isnan(f1) & ~np.isnan(f2)
    c = np.full(len(f1), np.nan, np.float32)
    d = np.abs(1200 * np.log2(f1[ok] / f2[ok]))
    idx = np.where(ok)[0][d < agree_cents]
    c[idx] = np.sqrt(f1[idx] * f2[idx])
    return P["t_f0"], c


def word_pitch(t, f, a, b, least=MIN_PITCH_FRAMES):
    """Median pitch (MIDI semitones) between a and b, or None with fewer than `least` trusted frames."""
    s = f[(t >= a) & (t <= b)]
    s = s[~np.isnan(s)]
    if len(s) < least:
        return None
    return float(np.median(69 + 12 * np.log2(s / 440.0)))


# ---- small numeric tools


def theil_sen(x, y):
    """Robust slope and intercept of y = p x + q (median of the pairwise slopes)."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if len(x) < 3:
        return float("nan"), float("nan")
    i, j = np.triu_indices(len(x), 1)
    dx = x[j] - x[i]
    ok = np.abs(dx) > 1e-6
    p = float(np.median((y[j] - y[i])[ok] / dx[ok]))
    q = float(np.median(y - p * x))
    return p, q


def rms_db(x):
    return float(20 * np.log10(np.sqrt(np.mean(np.square(x))) + 1e-9)) if len(x) else -120.0
