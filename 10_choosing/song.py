"""One song as the cut-point rules read it: the four stems, the beat grid, the bar starts, where the voice sings, title, tempo and length."""

import json
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from audio import SR

STEMS = ("drums", "bass", "other", "vocals")
VOICE_HOP_S = 0.05  # vocal activity grid
HALF_TIME_BPM = 80  # below this felt tempo, beats are subdivided by 2


# ---- beat grid


def onset_envelope(y_mono, hop=128):
    """Spectral flux of the drum stem."""
    S = np.abs(librosa.stft(y_mono, n_fft=1024, hop_length=hop))
    d = np.maximum(0, np.diff(np.log1p(20 * S), axis=1)).sum(0)
    return np.r_[0, d]


def refine_beats(b, drums_mono, search=0.028, win=6):
    """Beat This gives beats on a 20 ms grid. Each beat moves to the strongest drum onset within ±28 ms, then the grid is smoothed
    as a locally constant tempo (median over ±6 beats), so that time maps do not wobble."""
    hop = 128
    e = onset_envelope(drums_mono, hop)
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


def unit_beat_grid(beats, downbeats):
    """Beats and downbeat flags; a felt half-time song (< 80 BPM) gets its beats subdivided by 2, so every song has 80-160 units per minute."""
    b = np.array(beats, float)
    d = np.array(downbeats, float)
    flag = np.zeros(len(b), bool)
    flag[[int(np.argmin(np.abs(b - t))) for t in d]] = True
    bpm = 60 / np.median(np.diff(b))
    sub = 1
    if bpm < HALF_TIME_BPM:
        mid = (b[:-1] + b[1:]) / 2
        nb = np.empty(2 * len(b) - 1)
        nb[0::2] = b
        nb[1::2] = mid
        nf = np.zeros(len(nb), bool)
        nf[0::2] = flag
        b, flag, sub = nb, nf, 2
    return b, flag, sub


def voice_activity(v):
    """Where the lead voice sings, on a 50 ms grid, from the mono vocal stem: threshold max(−42 dB, P95 − 14 dB), short gaps (≤ 0.25 s)
    closed, short bursts (≤ 0.15 s) removed. Stricter than a plain gate, so that the gaps between phrases are seen.
    """
    hop = int(VOICE_HOP_S * SR)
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


# ---- the song


class Song:
    """What the cut-point rules and the skeleton read: stems, beats, bar starts, voice activity, title, tempo, length."""

    def __init__(
        self,
        song_id,
        stems,
        beats,
        downbeat_flags,
        voice_active,
        title,
        tempo,
        duration,
        words=None,
        replayed=None,
        bridge_end=None,
        genre=None,
        instruments=None,
    ):
        self.id = song_id
        self.genre = genre  # from song.json, for the generator's text (06_full_system)
        self.instruments = instruments  # {"other", "bass", "drums"} descriptions, in that order
        self.stems = stems  # {"drums","bass","other","vocals"}: float32 (n, 2), same length
        self.beats = np.asarray(beats, float)  # unit beats, refined on the drums (s)
        self.downbeats = self.beats[np.flatnonzero(downbeat_flags)]  # bar starts (s)
        self.voice_active = np.asarray(voice_active).astype(bool)  # 50 ms grid
        self.title, self.tempo, self.duration = title, tempo, duration
        self.words = words  # [(start_s, end_s, word)] or None
        self.replayed = replayed  # [(start_s, end_s)] or None
        self.bridge_end = bridge_end  # {"downbeat_s", "voice_off"} or None

    def local_bar(self, t):
        """Median bar length over the 9 bar starts around t."""
        i = int(np.argmin(np.abs(self.downbeats - t)))
        a = max(0, min(i - 4, len(self.downbeats) - 9))
        return float(np.median(np.diff(self.downbeats[a : a + 9])))

    def mix(self):
        """The full song = sum of its four stems (the same source as every system of the project)."""
        if not hasattr(self, "_mix"):
            self._mix = sum(self.stems[k] for k in STEMS).astype(np.float32)
        return self._mix


def read_stems(stem_paths):
    """Read the four stems and cut them to the shortest one."""
    st = {k: sf.read(stem_paths[k], dtype="float32", always_2d=True)[0] for k in STEMS}
    n = min(len(v) for v in st.values())
    return {k: v[:n] for k, v in st.items()}


def _optional_json(path):
    return json.load(open(path)) if Path(path).exists() else None


def load_song(folder):
    """A song folder (CONVENTIONS.md) → Song: unit grid from the Beat This beats,
    beats refined on the drums, vocal activity, tempo = 60 / median beat interval (rounded to 0.1), length rounded to 0.1 s.
    Two optional overrides, for songs whose tables are already computed:
      grid.npz  (keys beats, down, voc_on): used as is instead of the grid rebuilt from beats.npz;
      song.json "tempo" / "duration": used instead of the computed values."""
    folder = Path(folder)
    meta = json.load(open(folder / "song.json"))
    stems = read_stems({k: folder / "stems" / f"{k}.flac" for k in STEMS})
    n = len(stems["drums"])
    if (folder / "grid.npz").exists():
        g = np.load(folder / "grid.npz", allow_pickle=False)
        b, flag, voice = (
            np.asarray(g["beats"]),
            np.asarray(g["down"]),
            np.asarray(g["voc_on"]).astype(bool),
        )
    else:
        bt = np.load(folder / "beats.npz")
        b, flag, _ = unit_beat_grid(bt["bt_beats"], bt["bt_downbeats"])
        b = refine_beats(b, stems["drums"].mean(1))
        voice = voice_activity(stems["vocals"].mean(1))
    tempo = (
        meta["tempo"]
        if meta.get("tempo") is not None
        else round(float(60 / np.median(np.diff(b))), 1)
    )
    duration = meta["duration"] if meta.get("duration") is not None else round(n / SR, 1)
    lyr, rep, br = (
        _optional_json(folder / f) for f in ("lyrics.json", "replayed.json", "bridge_end.json")
    )
    return Song(
        meta["id"],
        stems,
        b,
        flag,
        voice,
        meta.get("title") or meta["id"],
        tempo,
        duration,
        words=[(float(w[1]), float(w[2]), w[0]) for w in lyr["words"]] if lyr else None,
        replayed=[(float(a), float(b_)) for a, b_ in rep["passages"]] if rep else None,
        bridge_end=br,
        genre=meta.get("genre"),
        instruments=meta.get("instruments"),
    )
