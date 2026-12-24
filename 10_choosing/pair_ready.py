"""Is a pair (A → B) ready: close tempos and the same notes? Measures only, no sound.

Tier: tempo ratio folded so that double and half count as the same tempo;
  strict  tempo within 4 % and note-profile correlation ≥ 0.60;   broad  within 8 % and ≥ 0.45;   otherwise not ready.
"""

import librosa
import numpy as np

from audio import SR

TEMPO_RATIO = {"strict": 1.04, "broad": 1.08}  # largest folded tempo ratio of each tier
NOTES_MIN = {"strict": 0.60, "broad": 0.45}  # smallest note-profile correlation of each tier
CHROMA_SR = 22050  # chroma computed at 22.05 kHz
CHROMA_HOP = 512
TUNING_SPAN_S = 150  # tuning estimated on the first 150 s of bass + other


def corr(u, v):
    """Pearson correlation of two 12-note profiles."""
    u = u - u.mean()
    v = v - v.mean()
    return float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9))


def fold_ratio(r):
    """Bring the tempo ratio between 0.71 and 1.41; returns (ratio, number of octave folds)."""
    folds = 0
    while r > 2**0.5:
        r /= 2
        folds -= 1
    while r < 2**-0.5:
        r *= 2
        folds += 1
    return r, folds


def per_beat_chroma(song):
    """Harmonic chroma: CQT chroma of bass + other (36 bins per octave, tuned), averaged between consecutive beats."""
    harm = song.stems["bass"].mean(1) + song.stems["other"].mean(1)
    tune = float(
        librosa.estimate_tuning(
            y=librosa.resample(harm[: TUNING_SPAN_S * SR], orig_sr=SR, target_sr=CHROMA_SR),
            sr=CHROMA_SR,
            n_fft=8192,
            resolution=0.005,
        )
    )
    y22 = librosa.resample(harm, orig_sr=SR, target_sr=CHROMA_SR)
    # tuning in CQT bins: thirds of a semitone
    c = librosa.feature.chroma_cqt(
        y=y22, sr=CHROMA_SR, hop_length=CHROMA_HOP, tuning=3 * tune, n_chroma=12, bins_per_octave=36
    )
    tt = librosa.frames_to_time(np.arange(c.shape[1]), sr=CHROMA_SR, hop_length=CHROMA_HOP)
    idx = np.searchsorted(tt, song.beats)
    return np.stack([c[:, i : max(i + 1, j)].mean(1) for i, j in zip(idx[:-1], idx[1:])])


def song_card(beats, chroma_h):
    """Tempo = 60 / median beat interval; 12-note profile = mean of the per-beat harmonic chroma over the whole song."""
    return dict(bpm=float(60 / np.median(np.diff(beats))), profile=np.asarray(chroma_h).mean(0))


def pair_tier(card_a, card_b):
    """Tempo gap (folded), note similarity, tier."""
    r, folds = fold_ratio(card_b["bpm"] / card_a["bpm"])
    notes = corr(card_a["profile"], card_b["profile"])
    lr = abs(np.log2(r))
    tier = (
        "strict"
        if lr <= np.log2(TEMPO_RATIO["strict"]) and notes >= NOTES_MIN["strict"]
        else (
            "broad" if lr <= np.log2(TEMPO_RATIO["broad"]) and notes >= NOTES_MIN["broad"] else None
        )
    )
    return dict(
        tempo_a=round(card_a["bpm"], 1),
        tempo_b=round(card_b["bpm"], 1),
        double_or_half=folds,
        tempo_gap_pct=round(100 * (r - 1), 1),
        same_notes=round(notes, 2),
        tier=tier,
    )


def rank_pairs(cards):
    """Every ordered pair of the given songs, ready ones first: strict before broad, then the highest note similarity."""
    out = [dict(a=a, b=b, **pair_tier(cards[a], cards[b])) for a in cards for b in cards if a != b]
    return sorted(out, key=lambda c: (c["tier"] is None, c["tier"] != "strict", -c["same_notes"]))
