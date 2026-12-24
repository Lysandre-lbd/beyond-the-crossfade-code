"""Read a prepared song folder and rebuild its tables: the beat grid moved onto the drum hits, the vocal activity,
the phrase boundaries. The folder stores only the raw Beat This output (beats.npz).
"""

import json
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

# ---- settings
SR = 44100
STEMS = ("drums", "bass", "other", "vocals")
HALF_TIME_BPM = 80  # below this, the felt tempo is half-time: beats are subdivided by 2
ONSET_HOP = 128  # spectral-flux hop on the drum stem
REFINE_SEARCH_S = 0.028  # a beat may move by at most ±28 ms onto a drum hit
REFINE_WINDOW = 6  # tempo smoothing: median over ±6 beats
REFINE_TEMPO_SPAN = 12  # local beat period: median of ±12 inter-beat intervals
REFINE_MIN_PEAK = 0.3  # a drum peak below 0.3 × the median peak is ignored
VOICE_HOP_S = 0.05  # vocal activity grid
VOICE_FLOOR_DB = -42.0  # vocal activity threshold: max(−42 dB, P95 − 14 dB)
VOICE_BELOW_P95_DB = 14.0
VOICE_GAP_FRAMES = 5  # gaps of ≤ 5 frames (0.25 s) inside a phrase are closed
VOICE_BURST_FRAMES = 3  # bursts of ≤ 3 frames (0.15 s) are removed
PHRASE_BARS = 4  # a phrase boundary is a bar start 4k bars after a section start


def read_stems(song_dir):
    """The four stems as float32 (n, 2), cut to the shortest one."""
    st = {
        k: sf.read(Path(song_dir) / "stems" / f"{k}.flac", dtype="float32", always_2d=True)[0]
        for k in STEMS
    }
    n = min(len(v) for v in st.values())
    return {k: v[:n] for k, v in st.items()}


def read_beats(song_dir):
    """Raw Beat This beats and downbeats (s)."""
    z = np.load(Path(song_dir) / "beats.npz")
    return np.asarray(z["bt_beats"]), np.asarray(z["bt_downbeats"])


def read_sections(song_dir):
    """All-In-One segments [(start, end, label)], or None when the song has no sections.json."""
    p = Path(song_dir) / "sections.json"
    if not p.exists():
        return None
    return [
        (float(g["start"]), float(g["end"]), g["label"]) for g in json.load(open(p))["segments"]
    ]


def unit_beat_grid(beats, downbeats):
    """Same rule as 10_choosing/song.py."""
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


def onset_envelope(y_mono, hop=ONSET_HOP):
    """Spectral flux (log-compressed magnitude, positive differences summed over frequency)."""
    S = np.abs(librosa.stft(y_mono, n_fft=1024, hop_length=hop))
    d = np.maximum(0, np.diff(np.log1p(20 * S), axis=1)).sum(0)
    return np.r_[0, d]


def refine_beats(b, drums_mono, search=REFINE_SEARCH_S, win=REFINE_WINDOW):
    """Same rule as 10_choosing/song.py."""
    e = onset_envelope(drums_mono, ONSET_HOP)
    fr = SR / ONSET_HOP
    r = b.copy()
    pk = np.zeros(len(b))
    for i, t in enumerate(b):
        a, c = max(0, int((t - search) * fr)), min(len(e), int((t + search) * fr) + 1)
        if c > a:
            k = a + int(np.argmax(e[a:c]))
            pk[i] = e[k]
            r[i] = k / fr
    # a weak peak is not a drum hit: keep the Beat This time there
    ok = pk > REFINE_MIN_PEAK * np.median(pk[pk > 0]) if (pk > 0).any() else np.zeros(len(b), bool)
    r = np.where(ok, r, b)
    # each beat = median of its neighbours projected with the local beat period
    n = len(r)
    ibi = np.diff(r)
    s = r.copy()
    for i in range(n):
        lo, hi = max(0, i - REFINE_TEMPO_SPAN), min(n - 1, i + REFINE_TEMPO_SPAN)
        p = np.median(ibi[lo:hi]) if hi > lo else ibi[0]
        j = np.arange(max(0, i - win), min(n, i + win + 1))
        s[i] = np.median(r[j] - (j - i) * p)
    return s


def voice_activity(v):
    """Same rule as 10_choosing/song.py."""
    hop = int(VOICE_HOP_S * SR)
    n = len(v) // hop
    d = 20 * np.log10(np.sqrt((v[: n * hop].reshape(n, hop) ** 2).mean(1)) + 1e-9)
    thr = max(VOICE_FLOOR_DB, np.percentile(d, 95) - VOICE_BELOW_P95_DB)
    on = d > thr
    out = on.copy()
    run = 0
    for i, x in enumerate(on):
        if not x:
            run += 1
        else:
            if 0 < run <= VOICE_GAP_FRAMES:
                out[i - run : i] = True
            run = 0
    run = 0
    for i, x in enumerate(np.r_[out, False]):
        if x:
            run += 1
        else:
            if 0 < run <= VOICE_BURST_FRAMES:
                out[i - run : i] = False
            run = 0
    return out


def phrase_boundaries(beats, down_flags, segments):
    """Bar starts at a multiple of 4 bars from the start of their All-In-One section; also returns every bar start."""
    beats = np.asarray(beats, float)
    down_flags = np.asarray(down_flags, bool)
    bar_starts = beats[:-1][down_flags[:-1]] if len(down_flags) == len(beats) else beats[down_flags]
    if segments:
        anchors = sorted(
            {
                float(bar_starts[np.argmin(np.abs(bar_starts - s))])
                for s, e, lab in segments
                if lab not in ("start", "end")
            }
        )
    else:
        anchors = [float(bar_starts[0])]
    out = []
    for d in bar_starts:
        start = max([b for b in anchors if b <= d + 1e-6], default=anchors[0])
        rank = int(np.sum((bar_starts >= start - 1e-6) & (bar_starts < d - 1e-6)))
        if rank % PHRASE_BARS == 0:
            out.append(float(d))
    return out, bar_starts


def song_tables(song_dir, stems=None):
    """The grid, the downbeat flags, the vocal activity and the duration of a song folder."""
    st = stems if stems is not None else read_stems(song_dir)
    bt_beats, bt_downbeats = read_beats(song_dir)
    b, flag, sub = unit_beat_grid(bt_beats, bt_downbeats)
    beats = refine_beats(b, st["drums"].mean(1))
    return dict(
        beats=beats,
        beats_raw=b,
        down=flag,
        sub=sub,
        voc_on=voice_activity(st["vocals"].mean(1)),
        dur=len(st["drums"]) / SR,
    )
