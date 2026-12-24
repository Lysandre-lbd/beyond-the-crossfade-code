"""Measures 6, 7 and 8b-8e: signal measures that need no downloaded model (essentia, librosa). For each clip and window:
6a roughness_<W>      sensory dissonance (essentia Dissonance, Plomp-Levelt) of the spectral peaks, mean over non-silent frames;
6b harmonicity_<W>    pitch salience (essentia PitchSalience), mean over non-silent frames;      (6a, 6b: windows E, Z, W8, WA)
7a phase_at_arrival   beats detected (librosa) separately in the 8 s before and after the arrival; the grid before, extended,
                      against the first 4 beats after: mean gap as a fraction of a beat (0 to 0.5); one value per clip;
7b tempo_cv_<W>       coefficient of variation of the intervals between detected beats in the window;
8b timbre_slope_<W>   steepest change per second of the MFCC distance (c1-c19, smoothed over 1 s) to the timbre of B (mean after the arrival);
8c level_jump_<W>     largest level gap between two consecutive seconds (1 s blocks every 0.25 s);
8d dip_<W>            drop-out: longest stretch 20 dB under the median level of A (0.1 s windows every 25 ms), like the pipeline's gate;
8e fifths_<W>         distance on the circle of fifths (essentia KeyExtractor): window against A for E and Z; 4 s before against 4 s after for W8.

  python handmade_measures.py --clips <clips CSV> --out <measure folder>     (environment with essentia and librosa)
"""

import argparse
import gc
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa

# ---- settings
SR = 44100  # analysis rate for consonance, levels and key
SR_BEATS = 22050  # librosa beat tracking and MFCC rate
FRAME, HOP = 4096, 2048  # consonance frames
SILENT_RMS = 1e-3  # frames quieter than this are skipped
PEAKS = dict(
    orderBy="frequency", minFrequency=20, maxFrequency=8000, maxPeaks=60, magnitudeThreshold=1e-5
)
MIN_BEAT_AUDIO_S = 3  # beat tracking / key need at least 3 s
ARRIVAL_SPAN_S = 8  # 7a: 8 s before and after the arrival
# 8b: B's timbre is averaged from arrival + 2 s (if 3 s remain), else from the arrival
B_TIMBRE_OFFSET_S = 2
# 8c: 1 s blocks every 0.25 s, compared 4 steps (1 s) apart
LEVEL_BLOCK_S, LEVEL_STEP_S, LEVEL_GAP_STEPS = (1.0, 0.25, 4)
# 8d, the drop-out: 0.1 s windows every 25 ms, 20 dB under the median level of A
DIP_WIN_S, DIP_STEP_S, DIP_DB = 0.1, 0.025, -20
# 8d: median level of A from 2 s to zone start - 1 s
REF_A_WIN_S, REF_A_STEP_S, REF_A_START_S = (0.5, 0.25, 2.0)
PITCH_CLASSES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
FLATS = {"Db": "C#", "Eb": "D#", "Gb": "F#", "Ab": "G#", "Bb": "A#"}


def fifths_distance(k1, k2):
    """Distance on the circle of fifths between two (key, mode); a minor key counts as its relative major."""

    def position(key, mode):
        pc = PITCH_CLASSES.index(FLATS.get(key, key))
        pc = (pc + 3) % 12 if mode == "minor" else pc
        return (pc * 7) % 12

    d = abs(position(*k1) - position(*k2)) % 12
    return min(d, 12 - d)


def db(x):
    return 10 * np.log10(np.mean(x.astype(np.float64) ** 2) + 1e-12)


class Tools:
    """The essentia and librosa objects, built once."""

    def __init__(self):
        import essentia

        essentia.log.warningActive = False
        import essentia.standard as es
        import librosa

        self.es, self.lr = es, librosa
        self.window = es.Windowing(type="hann")
        self.spectrum = es.Spectrum()
        self.peaks = es.SpectralPeaks(sampleRate=SR, **PEAKS)
        self.dissonance = es.Dissonance()
        self.salience = es.PitchSalience(sampleRate=SR)
        self.key = es.KeyExtractor(sampleRate=SR)

    def consonance(self, y):
        d, s = [], []
        for frame in self.es.FrameGenerator(y, frameSize=FRAME, hopSize=HOP, startFromZero=True):
            if np.sqrt(np.mean(frame**2)) < SILENT_RMS:
                continue
            sp = self.spectrum(self.window(frame))
            f, m = self.peaks(sp)
            if len(f) >= 2:
                d.append(float(self.dissonance(f, m)))
            s.append(float(self.salience(sp)))
        return (float(np.mean(d)) if d else None), (float(np.mean(s)) if s else None)

    def beats(self, y):
        if len(y) < MIN_BEAT_AUDIO_S * SR_BEATS:
            return np.array([])
        _, b = self.lr.beat.beat_track(y=y, sr=SR_BEATS, hop_length=512, units="time")
        return np.asarray(b)

    def tonality(self, y):
        if len(y) < MIN_BEAT_AUDIO_S * SR:
            return None
        k, m, _ = self.key(y.astype(np.float32))
        return (k, m)


def phase_at_arrival(T, y2, zone_end, duration):
    """7a: does B's beat land where A's beat grid would have put it? T: the Tools; y2: the clip, mono at 22.05 kHz; zone_end, duration: s."""
    t0 = max(0, zone_end - ARRIVAL_SPAN_S)
    before = T.beats(C.cut(y2, SR_BEATS, t0, zone_end)) + t0
    after = (
        T.beats(C.cut(y2, SR_BEATS, zone_end, min(duration, zone_end + ARRIVAL_SPAN_S))) + zone_end
    )
    if len(before) >= 4 and len(after) >= 3:
        period = float(np.median(np.diff(before)))
        ph = ((after[:4] - before[-1]) / period) % 1.0
        return float(np.mean(np.minimum(ph, 1 - ph)))
    return None


def timbre_slope_curve(T, y2, zone_end, duration):
    """8b: distance of each MFCC frame to B's mean timbre, smoothed over 1 s, and its slope per second.
    T: the Tools; y2: the clip, mono at 22.05 kHz; zone_end, duration: s. Returns (frame times, slope)."""
    M = T.lr.feature.mfcc(y=y2, sr=SR_BEATS, n_mfcc=20, hop_length=512)[1:]
    times = np.arange(M.shape[1]) * 512 / SR_BEATS
    b0 = zone_end + B_TIMBRE_OFFSET_S if duration - zone_end - B_TIMBRE_OFFSET_S >= 3 else zone_end
    ref = M[:, times >= b0].mean(1)
    dist = np.linalg.norm(M - ref[:, None], axis=0)
    k = int(SR_BEATS / 512)
    smooth = np.convolve(dist, np.ones(k) / k, mode="same")
    slope = np.full_like(smooth, np.nan)
    h = k // 2
    slope[h:-h] = np.abs(smooth[2 * h :] - smooth[: -2 * h]) / (2 * h * 512 / SR_BEATS)
    return times, slope


def level_curves(y, clip, duration):
    # 1 s levels for the jump (8c); 0.1 s levels against A's median for the drop-out (8d).
    blocks = np.arange(0, duration - LEVEL_BLOCK_S, LEVEL_STEP_S)
    levels = np.array([db(C.cut(y, SR, t, t + LEVEL_BLOCK_S)) for t in blocks])
    ref_a = float(
        np.median(
            [
                db(C.cut(y, SR, t, t + REF_A_WIN_S))
                for t in np.arange(REF_A_START_S, max(clip["zone_start"] - 1.0, 3.0), REF_A_STEP_S)
            ]
        )
    )
    steps = np.arange(0, duration - DIP_WIN_S, DIP_STEP_S)
    low = np.array([db(C.cut(y, SR, t, t + DIP_WIN_S)) - ref_a < DIP_DB for t in steps])
    return blocks, levels, steps, low


def longest_run(flags):
    run = best = 0
    for q in flags:
        run = run + 1 if q else 0
        best = max(best, run)
    return best


def measure(T, clip):
    y = C.decode(clip["file"], SR)
    duration = len(y) / SR
    y2 = T.lr.resample(y, orig_sr=SR, target_sr=SR_BEATS)
    W = C.windows(clip, duration, with_entry=True)
    v = {}
    for w, (a, b) in W.items():
        v[f"roughness_{w}"], v[f"harmonicity_{w}"] = T.consonance(C.cut(y, SR, a, b))
    ze = clip["zone_end"]
    v["phase_at_arrival"] = phase_at_arrival(T, y2, ze, duration)
    times, slope = timbre_slope_curve(T, y2, ze, duration)
    blocks, levels, steps, low = level_curves(y, clip, duration)
    key_a = T.tonality(C.cut(y, SR, 0, clip["zone_start"]))
    for w in C.WINDOWS:
        a, b = W[w]
        ibi = np.diff(T.beats(C.cut(y2, SR_BEATS, a, b)))
        v[f"tempo_cv_{w}"] = float(np.std(ibi) / np.mean(ibi)) if len(ibi) >= 3 else None
        s = (times >= a) & (times <= b) & np.isfinite(slope)
        v[f"timbre_slope_{w}"] = float(np.max(slope[s])) if s.any() else None
        i = np.where(
            (blocks >= a)
            & (blocks + 2.0 <= b)
            & (np.arange(len(blocks)) + LEVEL_GAP_STEPS < len(levels))
        )[0]
        v[f"level_jump_{w}"] = (
            float(np.max(np.abs(levels[i + LEVEL_GAP_STEPS] - levels[i]))) if len(i) else None
        )
        s = (steps >= a) & (steps + DIP_WIN_S <= b)
        v[f"dip_{w}"] = round(longest_run(low[s]) * DIP_STEP_S, 3)
        if w == "W8":
            k1, k2 = T.tonality(C.cut(y, SR, a, ze)), T.tonality(C.cut(y, SR, ze, b))
        else:
            k1, k2 = key_a, T.tonality(C.cut(y, SR, a, b))
        v[f"fifths_{w}"] = fifths_distance(k1, k2) if (k1 and k2) else None
    return v


def main():
    a = C.common_args(argparse.ArgumentParser(description=__doc__.splitlines()[0])).parse_args()
    store = C.ResultsFile(a.out, "handmade", dict(method=__doc__.strip()))
    T = Tools()
    n = 0
    for clip in C.selected(C.read_clips(a.clips), a):
        if store.done(clip["id"]) or (a.limit is not None and n >= a.limit):
            continue
        C.wait_for_memory(40)
        store.put(clip["id"], measure(T, clip))
        n += 1
        gc.collect()
        C.log("handmade", clip["id"], n, journal=a.journal)


if __name__ == "__main__":
    main()
