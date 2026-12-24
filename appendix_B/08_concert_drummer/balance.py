"""Levels of the concert mix: where the voice sings, how far the drums are over or under the voice, and the voice brought forward.

The rule: the added drummer may be loud, but never in front of the voice. "In front" is measured in the band where the voice
lives (300–4,000 Hz), on the worst sung window of 3 s. Full-band, the low end of the kick alone puts the drums level with the voice.
"""

import sys
from pathlib import Path

import numpy as np
import scipy.signal as sg

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "10_choosing")]
from audio import SR  # noqa

# ---- settings
VOICE_BAND_HZ = (300, 4000)  # the band where drums and voice compete
# a 1 s window is sung when the voice is within 15 dB of its level over the excerpt
SUNG_BELOW_MEAN_DB = 15
SUNG_SHARE = 0.8  # a 3 s window counts when at least 80 % of it is sung
WINDOW_S = 3  # length of the windows on which the worst case is read
PRESENCE_GAIN_DB = 3.0  # high shelf on the voice, +3 dB...
# corner of that shelf: 2.5 kHz ("more treble", so that the voice cuts through the drums)
PRESENCE_CORNER_HZ = 2500.0

_VOICE_BAND = sg.butter(4, list(VOICE_BAND_HZ), "bp", fs=SR, output="sos")


def rms_db(x):
    """Root-mean-square level in dB (amplitude), computed in float64."""
    return float(20 * np.log10(np.sqrt(np.mean(np.asarray(x, np.float64) ** 2)) + 1e-12))


def sung_windows(vocals):
    """1 s windows (every 0.5 s) where the voice sings: [(first sample, last sample)]."""
    ref = rms_db(vocals)
    return [
        (i, i + SR)
        for i in range(0, len(vocals) - SR, SR // 2)
        if rms_db(vocals[i : i + SR]) > ref - SUNG_BELOW_MEAN_DB
    ]


def drums_over_voice(drums, vocals, windows):
    """In the voice band: (drums − voice over all sung windows, in dB; the worst sung window of 3 s; number of 3 s windows).
    A positive worst window means that somewhere the drums are in front of the voice."""
    sung = np.zeros(len(vocals), bool)
    for a, b in windows:
        sung[a:b] = True
    d = sg.sosfiltfilt(_VOICE_BAND, drums.mean(1))
    v = sg.sosfiltfilt(_VOICE_BAND, vocals.mean(1))
    w = WINDOW_S * SR
    worst = [
        rms_db(d[i : i + w]) - rms_db(v[i : i + w])
        for i in range(0, len(v) - w, SR)
        if sung[i : i + w].mean() >= SUNG_SHARE
    ]
    return float(rms_db(d[sung]) - rms_db(v[sung])), float(max(worst)), len(worst)


def presence_shelf(vocals, gain_db=PRESENCE_GAIN_DB, corner_hz=PRESENCE_CORNER_HZ):
    """High shelf on the voice (RBJ cookbook formula, Q = 0.707)."""
    A = 10 ** (gain_db / 40)
    w = 2 * np.pi * corner_hz / SR
    al = np.sin(w) / 2 * np.sqrt(2)
    c = np.cos(w)
    b = [
        A * ((A + 1) + (A - 1) * c + 2 * np.sqrt(A) * al),
        -2 * A * ((A - 1) + (A + 1) * c),
        A * ((A + 1) + (A - 1) * c - 2 * np.sqrt(A) * al),
    ]
    a = [
        (A + 1) - (A - 1) * c + 2 * np.sqrt(A) * al,
        2 * ((A - 1) - (A + 1) * c),
        (A + 1) - (A - 1) * c - 2 * np.sqrt(A) * al,
    ]
    return sg.lfilter(np.array(b) / a[0], np.array(a) / a[0], vocals, axis=0).astype(np.float32)
