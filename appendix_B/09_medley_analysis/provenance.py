"""What the medley is made of: for each passage located by its lyrics, is each stem the same recording as the record, or was it
played again?

The record passage is brought onto the time of the medley by t_medley = a · t_record + b (robust line between the times of the
same words, then a fine search of ±3 % and ±1.5 s on the onsets of the stem). Four measures per stem: correlation of the onset
envelopes; drift (robust spread, in ms, of the local lag over 2 s windows: a copy has none); correlation of the spectrograms
(64 bands, in dB); for the voice, median pitch gap in cents once the whole-semitone transposition is removed.
Verdict: "same recording" needs all of them on the "same" side; "played again" needs one on the "again" side; else "uncertain".
Limit: "played again" only means "what dominates this stem is not the record" (a record 6 dB under other music is not found).

    python provenance.py <medley folder>      →  analysis/provenance.json     (needs analysis/lyrics_map.json)
"""

import sys
from pathlib import Path

import librosa
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import SR, STEMS, Medley, rms_db, theil_sen  # noqa

# ---- settings
HOP = 256  # 8 ms
HOP_S = HOP / SR
PITCH_STEP_S = 512 / 22050
MIN_WORDS = 12
MAX_PASSAGE_S = 60.0
MARGIN_S = 2.0
ABSENT_DB = -50
SEARCH_TEMPO = 0.03  # fine search of the tempo ratio, ±3 % by steps of 0.2 %...
SEARCH_TEMPO_STEP = 0.002
SEARCH_LAG_S = 1.5  # ... and of the offset, ±1.5 s
DRIFT_WINDOW_S, DRIFT_STEP_S, DRIFT_LAG_S = 2.0, 1.0, 0.15
MIN_VOICE_FRAMES = 50
# The thresholds of the verdict: all four measures on the "same" side, or one on the "again" side.
THRESHOLDS = dict(
    onsets_same=0.5,
    drift_same_ms=3.0,
    spectrum_same=0.8,
    voice_same=20.0,
    onsets_again=0.3,
    drift_again_ms=10.0,
    spectrum_again=0.5,
    voice_again=30.0,
)


def onset_envelope(y):
    return librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP, n_fft=1024).astype(np.float32)


def onto_medley(values, step_s, a, b, n, t0_record=0.0, t0_medley=0.0):
    """Bring a sequence measured on the record (step step_s, starting at t0_record) onto the grid of the medley (n points, same step)."""
    tm = t0_medley + np.arange(n) * step_s
    x = ((tm - b) / a - t0_record) / step_s
    return np.interp(x, np.arange(len(values)), values, left=0.0, right=0.0)


def best_lag(u, v, most):
    """Normalised correlation of u and v for lags of −most to +most frames: (best value, interpolated lag). Positive lag: v is late on u."""
    u = u - u.mean()
    v = v - v.mean()
    den = np.sqrt((u**2).sum() * (v**2).sum()) + 1e-12
    full = np.correlate(v, u, mode="full") / den
    c = len(u) - 1
    seg = full[c - most : c + most + 1]
    k = int(np.argmax(seg))
    d = 0.0
    if 0 < k < len(seg) - 1:
        y0, y1, y2 = seg[k - 1], seg[k], seg[k + 1]
        if (y0 - 2 * y1 + y2) != 0:
            d = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
    return float(seg[k]), float(k - most + d)


def refine(em, eo, a0, b0, t0_medley, t0_record, span=SEARCH_TEMPO):
    """Search a around a0 and b around b0 for the best correlation of the onsets: (correlation, a, b)."""
    best = (-1.0, a0, b0)
    most = int(SEARCH_LAG_S / HOP_S)
    for a in a0 * (1 + np.arange(-span, span + 1e-9, SEARCH_TEMPO_STEP)):
        w = onto_medley(eo, HOP_S, a, b0, len(em), t0_record=t0_record, t0_medley=t0_medley)
        c, lag = best_lag(em, w, most)
        if c > best[0]:
            best = (c, float(a), float(b0 + lag * HOP_S))
    return best


def local_lags(em, eo_warped):
    """Local lag by windows: (lags in ms, correlations), on the windows where neither envelope is flat."""
    n = int(DRIFT_WINDOW_S / HOP_S)
    p = int(DRIFT_STEP_S / HOP_S)
    most = int(DRIFT_LAG_S / HOP_S)
    lags, cors = [], []
    for i in range(0, len(em) - n, p):
        u, v = em[i : i + n], eo_warped[i : i + n]
        if u.std() < 1e-6 or v.std() < 1e-6:
            continue
        c, lag = best_lag(u, v, most)
        lags.append(lag * HOP_S * 1000)
        cors.append(c)
    return np.array(lags), np.array(cors)


def log_mel(y):
    S = librosa.feature.melspectrogram(
        y=y, sr=SR, n_fft=2048, hop_length=1024, n_mels=64, fmax=11000
    )
    return librosa.power_to_db(S + 1e-10).astype(np.float32)


def spectrum_correlation(ym, yo, a, b, t0_medley, t0_record):
    """Correlation of the log-mel spectrograms of the medley passage ym and the record passage yo, the record brought onto
    the medley's time by t_medley = a · t_record + b; t0_medley, t0_record: start of each passage (s)."""
    Lm, Lo = log_mel(ym), log_mel(yo)
    step = 1024 / SR
    W = np.stack(
        [
            onto_medley(Lo[k], step, a, b, Lm.shape[1], t0_record=t0_record, t0_medley=t0_medley)
            for k in range(Lo.shape[0])
        ]
    )
    ok = (W != 0).any(0)
    A = Lm[:, ok]
    Bm = W[:, ok]
    A = A - A.mean(1, keepdims=True)
    Bm = Bm - Bm.mean(1, keepdims=True)
    return float((A * Bm).sum() / (np.sqrt((A**2).sum() * (Bm**2).sum()) + 1e-12))


def voice_gap(fm, fo, step_s, a, b, t0_medley, t0_record):
    """Median pitch gap (cents) with the whole-semitone transposition removed: (gap, transposition, number of common frames)."""
    cm = 1200 * np.log2(fm / 440.0)
    co = 1200 * np.log2(fo / 440.0)
    tm = t0_medley + np.arange(len(fm)) * step_s
    idx = np.round(((tm - b) / a - t0_record) / step_s).astype(int)
    ok = (idx >= 0) & (idx < len(fo)) & ~np.isnan(cm)
    d = cm[ok] - co[idx[ok]]
    d = d[~np.isnan(d)]
    if len(d) < MIN_VOICE_FRAMES:
        return float("nan"), float("nan"), int(len(d))
    tr = float(np.round(np.median(d) / 100.0))
    return float(np.median(np.abs(d - 100 * tr))), tr, int(len(d))


def compare(ym, yo, a0, b0, t0_medley, t0_record, voice_pitch=None):
    """Compare a passage of the medley (ym) with a passage of the record (yo). a0, b0: first estimate of t_medley = a · t_record + b.
    voice_pitch: (pitch of the medley passage, pitch of the record passage) for the vocal stem."""
    em, eo = onset_envelope(ym), onset_envelope(yo)
    c, a, b = refine(em, eo, a0, b0, t0_medley, t0_record)
    w = onto_medley(eo, HOP_S, a, b, len(em), t0_record=t0_record, t0_medley=t0_medley)
    lags, cors = local_lags(em, w)
    spread = (
        float(1.4826 * np.median(np.abs(lags - np.median(lags))))
        if len(lags) >= 5
        else float("nan")
    )
    r = dict(
        a=round(a, 4),
        b=round(b, 3),
        onsets=round(c, 3),
        drift_ms=round(spread, 1),
        local_correlation=round(float(np.median(cors)), 3) if len(cors) else float("nan"),
        windows=int(len(lags)),
        spectrum=round(spectrum_correlation(ym, yo, a, b, t0_medley, t0_record), 3),
    )
    if voice_pitch is not None:
        gap, tr, n = voice_gap(
            voice_pitch[0], voice_pitch[1], PITCH_STEP_S, a, b, t0_medley, t0_record
        )
        r.update(
            voice_cents=round(gap, 1) if gap == gap else None, transposition=tr, voice_frames=n
        )
    return r


def verdict(r, S=THRESHOLDS):
    same = (
        r["onsets"] >= S["onsets_same"]
        and r["drift_ms"] <= S["drift_same_ms"]
        and r["spectrum"] >= S["spectrum_same"]
    )
    if r.get("voice_cents") is not None:
        same = same and r["voice_cents"] <= S["voice_same"]
    again = (
        r["onsets"] < S["onsets_again"]
        or r["drift_ms"] >= S["drift_again_ms"]
        or r["spectrum"] <= S["spectrum_again"]
        or (r.get("voice_cents") is not None and r["voice_cents"] >= S["voice_again"])
    )
    return "same recording" if same else ("played again" if again else "uncertain")


def main(folder):
    M = Medley(folder)
    runs = M.read("lyrics_map.json")["runs"]
    PM = M.descriptors(M.name)
    rows = []
    for s in runs:
        if s["confidence"] != "sure" or s["words"] < MIN_WORDS:
            continue
        record = s["record"]
        PO = M.descriptors(record)
        pt = np.array(s["word_times"])
        p, q = theil_sen(pt[:, 1], pt[:, 0])  # t_medley = p · t_record + q
        m0, m1 = s["m0"], min(s["m1"], s["m0"] + MAX_PASSAGE_S)
        r0 = (m0 - q) / p - MARGIN_S
        r1 = (m1 - q) / p + MARGIN_S
        row = dict(
            record=record,
            medley=[round(m0, 1), round(m1, 1)],
            record_s=[round(r0, 1), round(r1, 1)],
            tempo_slope_from_words=round(p, 4),
            stems={},
        )
        for stem in STEMS:
            ym = M.stem(M.name, stem)[int(m0 * SR) : int(m1 * SR)]
            yo = M.stem(record, stem)[int(max(0, r0) * SR) : int(r1 * SR)]
            if rms_db(ym) < ABSENT_DB or rms_db(yo) < ABSENT_DB:
                row["stems"][stem] = dict(
                    verdict="stem absent",
                    level_medley=round(rms_db(ym), 1),
                    level_record=round(rms_db(yo), 1),
                )
                continue
            pitch = None
            if stem == "vocals":
                pitch = (
                    PM["f0_pyin"][(PM["t_f0"] >= m0) & (PM["t_f0"] < m1)],
                    PO["f0_pyin"][(PO["t_f0"] >= max(0, r0)) & (PO["t_f0"] < r1)],
                )
            r = compare(ym, yo, p, q, t0_medley=m0, t0_record=max(0, r0), voice_pitch=pitch)
            r["verdict"] = verdict(r)
            row["stems"][stem] = r
            print(
                f"{record:20s} {m0:6.1f}-{m1:6.1f}  {stem:7s} onsets {r['onsets']:.2f}  drift {r['drift_ms']:6.1f} ms  spectrum {r['spectrum']:+.2f}  "
                + (
                    f"voice {r.get('voice_cents')} cents (transp. {r.get('transposition')})  "
                    if stem == "vocals"
                    else ""
                )
                + "-> "
                + r["verdict"],
                flush=True,
            )
        rows.append(row)
    M.write(dict(thresholds=THRESHOLDS, passages=rows), "provenance.json")


if __name__ == "__main__":
    main(sys.argv[1])
