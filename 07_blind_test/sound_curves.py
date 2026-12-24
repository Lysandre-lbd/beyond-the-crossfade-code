"""Two hand-made measures of a render, compared with the judge at the same instants:
  - timbre(t): 1 − cosine between the mean log-mel spectra (40 bands) of the 1.5 s before and the 1.5 s after t;
  - jump(t): |level of the second after t − level of the second before t| in dB.
Curves are cached at 20 Hz, one file per render.
"""

from pathlib import Path

import librosa
import numpy as np

# ---- settings
SR = 22050  # analysis sample rate
HOP = int(0.05 * SR)  # curves at 20 Hz
N_MELS = 40
TIMBRE_HALF = 30  # frames: 1.5 s on each side
JUMP_HALF = 20  # frames: 1 s on each side
AROUND_S = 0.5  # a measure "at a mark" is the maximum within this distance


def timbre_curve(log_mel):
    """1 − cosine of the centred mean spectra before and after each frame."""
    k = TIMBRE_HALF
    out = np.full(len(log_mel), np.nan)
    for i in range(k, len(log_mel) - k):
        u, v = log_mel[i - k : i].mean(0), log_mel[i : i + k].mean(0)
        u, v = u - u.mean(), v - v.mean()
        out[i] = 1 - float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9))
    return out


def jump_curve(energy):
    """The level jump at each frame (dB), with running sums."""
    c = np.concatenate([[0], np.cumsum(energy)])
    n = len(energy)
    out = np.full(n, np.nan)
    k = JUMP_HALF
    for i in range(k, n - k):
        out[i] = abs(
            10 * np.log10((c[i + k] - c[i]) / k + 1e-12)
            - 10 * np.log10((c[i] - c[i - k]) / k + 1e-12)
        )
    return out


def curves(audio_path, key, cache_dir):
    """All curves of one render, from the cache `<cache_dir>/<key>.npz` if it exists."""
    f = Path(cache_dir) / f"{key}.npz"
    if f.exists():
        z = np.load(f)
        return {k: z[k] for k in z.files}
    y, _ = librosa.load(audio_path, sr=SR, mono=True)
    log_mel = np.log(
        librosa.feature.melspectrogram(y=y, sr=SR, n_mels=N_MELS, hop_length=HOP, n_fft=2048) + 1e-9
    ).T
    energy = librosa.feature.rms(y=y, frame_length=HOP, hop_length=HOP, center=False)[0] ** 2
    centre = librosa.feature.spectral_centroid(y=y, sr=SR, hop_length=HOP, n_fft=2048)[0]
    onsets = librosa.onset.onset_detect(y=y, sr=SR, hop_length=512, units="time")
    d = dict(
        tim=timbre_curve(log_mel).astype(np.float32),
        saut=jump_curve(energy).astype(np.float32),
        niv=(10 * np.log10(energy + 1e-12)).astype(np.float32),
        cen=centre.astype(np.float32),
        attaques=np.asarray(onsets, np.float32),
        duree=np.array(len(y) / SR),
    )
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    np.savez(f, **d)
    return d


def around(curve, t, half=AROUND_S):
    """Maximum of a 20 Hz curve on [t − half, t + half]."""
    a, b = max(0, int(round((t - half) / 0.05))), int(round((t + half) / 0.05)) + 1
    w = curve[a:b]
    return float(np.nanmax(w)) if np.isfinite(w).any() else np.nan


def zone_summary(d, zone_start, zone_end):
    """Largest change of timbre and largest level jump inside the zone (lower = 'better' for these measures)."""
    a, b = int(round((zone_start + 0.5) / 0.05)), int(round(zone_end / 0.05))
    return dict(
        timbre_max=float(np.nanmax(d["tim"][a:b])), saut_max_db=float(np.nanmax(d["saut"][a:b]))
    )
