"""One song as the excerpt builder reads it: the four stems, the beat grid and the voice activity.

Song folder (see CONVENTIONS.md):
    stems/{drums,bass,other,vocals}.flac   44.1 kHz stereo
    beats.npz                              bt_beats, bt_downbeats (seconds)
    grid.npz        (optional)             beats, down (bool per beat), voc_on (bool every 50 ms): used as it is
Without grid.npz the grid is computed from beats.npz: half-time grids are doubled, beats are refined on the drum
onsets, and the voice activity is read from the vocal stem.
"""

from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

SR = 44100
STEMS = ("drums", "bass", "other", "vocals")
VOICE_HOP_S = 0.05  # voice activity grid: 50 ms


def onset_env(y_mono, hop=128):
    S = np.abs(librosa.stft(y_mono, n_fft=1024, hop_length=hop))
    d = np.maximum(0, np.diff(np.log1p(20 * S), axis=1)).sum(0)
    return np.r_[0, d]


def refine_beats(b, drums_mono, search=0.028, win=6):
    """Same rule as refine_beats in 10_choosing/song.py."""
    hop = 128
    e = onset_env(drums_mono, hop)
    fr = SR / hop
    r = b.copy()
    pk = np.zeros(len(b))
    for i, t in enumerate(b):
        a, c = max(0, int((t - search) * fr)), min(len(e), int((t + search) * fr) + 1)
        if c > a:
            k = a + int(np.argmax(e[a:c]))
            pk[i] = e[k]
            r[i] = k / fr
    ok = pk > 0.3 * np.median(pk[pk > 0]) if (pk > 0).any() else np.zeros(len(b), bool)
    r = np.where(ok, r, b)
    n = len(r)
    ibi = np.diff(r)
    s = r.copy()
    for i in range(n):
        lo, hi = max(0, i - 12), min(n - 1, i + 12)
        p = np.median(ibi[lo:hi]) if hi > lo else ibi[0]
        j = np.arange(max(0, i - win), min(n, i + win + 1))
        s[i] = np.median(r[j] - (j - i) * p)
    return s


def beat_grid(beats, downbeats):
    """Same rule as unit_beat_grid in 10_choosing/song.py."""
    b = np.array(beats, float)
    d = np.array(downbeats, float)
    flag = np.zeros(len(b), bool)
    flag[[int(np.argmin(np.abs(b - t))) for t in d]] = True
    bpm = 60 / np.median(np.diff(b))
    sub = 1
    if bpm < 80:
        mid = (b[:-1] + b[1:]) / 2
        nb = np.empty(2 * len(b) - 1)
        nb[0::2] = b
        nb[1::2] = mid
        nf = np.zeros(len(nb), bool)
        nf[0::2] = flag
        b, flag, sub = nb, nf, 2
    return b, flag, sub


def voiced(v, hop_s=VOICE_HOP_S):
    """Same rule as voice_activity in 10_choosing/song.py."""
    hop = int(hop_s * SR)
    n = len(v) // hop
    d = 20 * np.log10(np.sqrt((v[: n * hop].reshape(n, hop) ** 2).mean(1)) + 1e-9)
    thr = max(-42.0, np.percentile(d, 95) - 14.0)
    on = d > thr
    out = on.copy()
    run = 0
    for i, x in enumerate(on):
        if not x:
            run += 1
        else:
            if 0 < run <= 5:
                out[i - run : i] = True
            run = 0
    run = 0
    for i, x in enumerate(np.r_[out, False]):
        if x:
            run += 1
        else:
            if 0 < run <= 3:
                out[i - run : i] = False
            run = 0
    return out


class Song:
    """stems (dict of (n, 2) float32), beats (s), bar_starts (s), voice_active (bool every 50 ms)."""

    def __init__(self, folder):
        folder = Path(folder)
        self.id = folder.name
        self.stems = {
            k: sf.read(folder / "stems" / f"{k}.flac", dtype="float32", always_2d=True)[0]
            for k in STEMS
        }
        n = min(len(v) for v in self.stems.values())
        self.stems = {k: v[:n] for k, v in self.stems.items()}
        if (folder / "grid.npz").exists():
            g = np.load(folder / "grid.npz", allow_pickle=False)
            self.beats = np.asarray(g["beats"])
            self.bar_starts = self.beats[np.flatnonzero(g["down"])]
            self.voice_active = np.asarray(g["voc_on"]).astype(bool)
        else:
            P = np.load(folder / "beats.npz")
            b, flag, _ = beat_grid(P["bt_beats"], P["bt_downbeats"])
            self.beats = refine_beats(b, self.stems["drums"].mean(1))
            self.bar_starts = self.beats[np.flatnonzero(flag)]
            self.voice_active = voiced(self.stems["vocals"].mean(1)).astype(bool)
        self._mix = None

    def mix(self):
        """the full mix = sum of the four stems (the same source as the generated systems)."""
        if self._mix is None:
            self._mix = sum(self.stems[k] for k in STEMS).astype(np.float32)
        return self._mix

    def release(self):
        self._mix = None
