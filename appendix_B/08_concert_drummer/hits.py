"""The hit table of a song: every attack of its drum stem, with its time, its kind (kick, snare, hi-hat...) and its peak.

An onset detector on the drum stem alone, then thresholds on the energy of three bands. Nothing is learned.

    python hits.py <song folder> [<song folder> ...]      →  work/08_concert_drummer/<song id>/hits.json
"""

import json
import sys
from pathlib import Path

import librosa
import numpy as np
import scipy.signal as sg
import soundfile as sf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "10_choosing")]
from audio import SR  # noqa

# ---- settings
ONSET_HOP = 256  # onset detector hop, in samples at 44.1 kHz
ONSET_DELTA = 0.07  # onset detector threshold
ONSET_WAIT = 3  # onset detector: frames to wait after an onset
LOW_BAND_HZ = 150  # "low" band: below 150 Hz (kick)
MID_BAND_HZ = (150, 2500)  # "mid" band (snare body)
HIGH_BAND_HZ = 5000  # "high" band: above 5 kHz (hi-hat, cymbal)
CLASS_WINDOW_S = 0.06  # a hit is classified on its first 60 ms
FIRST_PEAK_WINDOW_S = 0.03  # first peak measure: 30 ms (kept for the table and the −40 dB floor)
FLOOR_DB = -40  # attacks more than 40 dB under the loudest sample of the stem are dropped
KICK_LOW_SHARE = 0.45  # low share above this: a kick
KICK_HAT_HIGH_SHARE = 0.04  # ... with a hi-hat in the same attack when the high share is above this
SNARE_MID_SHARE = 0.35  # mid share above this (and not a kick): a snare
# a snare with a hi-hat in the same attack when the high share is above this
SNARE_HAT_HIGH_SHARE = 0.30
HAT_HIGH_SHARE = 0.35  # high share above this (neither kick nor snare): a hi-hat, or a cymbal if its treble lasts
CYMBAL_TAIL_DB = -20  # cymbal: treble 0.4–0.5 s later still within 20 dB of the attack...
CYMBAL_FREE_S = 0.3  # ... and no other attack for 0.3 s
# "clean" hit: no other attack before this long
CLEAN_FREE_S = dict(K=0.18, S=0.18, H=0.09, Y=0.8, KH=0.18, SH=0.18)
CLEAN_BEFORE_DB = -12  # "clean" hit: the 15 ms before it are at least 12 dB under its peak
CLEAN_BELOW_LOUDEST_DB = 30  # "clean" hit: at most 30 dB under the loudest hit of its kind
PEAK_WINDOW_S = 0.1  # the peak is read over the first 100 ms...
PEAK_WINDOW_MIN_S = 0.03  # ... or up to the next attack, never less than 30 ms

# Kinds: K kick, S snare, H hi-hat, Y cymbal, KH / SH kick or snare with a hi-hat in the same attack, ? unknown.
FAMILY = dict(K="K", KH="K", S="S", SH="S", H="H")  # what the drummer plays for each kind


def band_signals(mono):
    """The drum stem in the three bands (zero-phase filters, so that the bands stay aligned with the attacks)."""
    filters = [
        sg.butter(4, LOW_BAND_HZ, "lp", fs=SR, output="sos"),
        sg.butter(4, list(MID_BAND_HZ), "bp", fs=SR, output="sos"),
        sg.butter(4, HIGH_BAND_HZ, "hp", fs=SR, output="sos"),
    ]
    return [sg.sosfiltfilt(f, mono) for f in filters]


def classify(low, mid, high, treble_tail_db, free_s):
    """The kind of one hit from the share of its energy in each band."""
    if low > KICK_LOW_SHARE:
        return "KH" if high > KICK_HAT_HIGH_SHARE else "K"
    if mid > SNARE_MID_SHARE and low <= KICK_LOW_SHARE:
        return "SH" if high > SNARE_HAT_HIGH_SHARE else "S"
    if high > HAT_HIGH_SHARE:
        return "Y" if treble_tail_db > CYMBAL_TAIL_DB and free_s > CYMBAL_FREE_S else "H"
    return "?"


def detect_hits(drums):
    """drums: the drum stem, float32 (n, 2). Returns the hit table, a list of dicts:
      t, sample     where the detector puts the attack (it steps back to the dip before the stroke, sometimes by more than 30 ms)
      kind          K, S, H, Y, KH, SH or ?
      peak_db       peak of the first 30 ms (see peaks_over_100ms for the measure the drummer uses)
      free_s        time to the next attack
      before_db     level of the 15 ms before the attack, against the peak
      band_shares   share of the energy of the first 60 ms in the low, mid and high band
      treble_tail_db, clean
    Numbers are rounded as they are stored in hits.json: the rules downstream read the rounded values.
    """
    mono = drums.mean(1)
    onsets = librosa.onset.onset_detect(
        y=mono,
        sr=SR,
        hop_length=ONSET_HOP,
        backtrack=True,
        units="samples",
        delta=ONSET_DELTA,
        wait=ONSET_WAIT,
    )
    bands = band_signals(mono)
    n60 = int(CLASS_WINDOW_S * SR)
    loudest = np.abs(mono).max()
    hits = []
    for i, o in enumerate(onsets):
        nxt = onsets[i + 1] if i + 1 < len(onsets) else len(mono)
        seg = mono[o : o + n60]
        if len(seg) < n60:
            continue
        peak = float(np.abs(mono[o : o + int(FIRST_PEAK_WINDOW_S * SR)]).max())
        if peak < loudest * 10 ** (FLOOR_DB / 20):
            continue
        # share of the energy in each band: this is what tells a kick from a snare from a hi-hat
        energy = np.array([float(np.sum(b[o : o + n60] ** 2)) for b in bands]) + 1e-12
        total = float(np.sum(seg**2)) + 1e-12
        shares = energy / total
        # a cymbal keeps ringing in the treble; a hi-hat does not
        late = float(np.sqrt(np.mean(bands[2][o + int(0.4 * SR) : o + int(0.5 * SR)] ** 2) + 1e-12))
        attack = float(np.sqrt(energy[2] / n60))
        before = float(np.sqrt(np.mean(mono[max(0, o - int(0.015 * SR)) : o] ** 2) + 1e-12))
        low, mid, high = shares
        kind = classify(low, mid, high, 20 * np.log10(late / attack), (nxt - o) / SR)
        hits.append(
            dict(
                t=round(o / SR, 4),
                sample=int(o),
                kind=kind,
                peak_db=round(20 * np.log10(peak + 1e-9), 1),
                free_s=round((nxt - o) / SR, 3),
                before_db=round(20 * np.log10(before / (peak + 1e-9)), 1),
                band_shares=[round(float(x), 3) for x in shares],
                treble_tail_db=round(float(20 * np.log10(late / attack)), 1),
            )
        )
    mark_clean(hits)
    return hits


def mark_clean(hits):
    """A "clean" hit stands alone: nothing right before it, nothing too soon after it, and not a ghost of its kind.
    The drummer does not read this flag; it is counted in hits.csv."""
    for kind in set(h["kind"] for h in hits):
        top = max(h["peak_db"] for h in hits if h["kind"] == kind)
        for h in hits:
            if h["kind"] == kind:
                h["clean"] = bool(
                    kind in CLEAN_FREE_S
                    and h["free_s"] >= CLEAN_FREE_S[kind]
                    and h["before_db"] <= CLEAN_BEFORE_DB
                    and h["peak_db"] >= top - CLEAN_BELOW_LOUDEST_DB
                )


def peaks_over_100ms(hits, drums):
    """The same table with the peak read over the first 100 ms of each hit (or up to the next attack).
    Why: the detector steps back to the dip before the stroke, so the first 30 ms often miss the stroke itself.
    The drummer sets the level of each added hit from this peak."""
    mono = np.abs(drums.mean(1))
    out = []
    for h in hits:
        h = dict(h)
        stop = h["sample"] + int(min(PEAK_WINDOW_S, max(h["free_s"], PEAK_WINDOW_MIN_S)) * SR)
        h["peak_db"] = round(float(20 * np.log10(mono[h["sample"] : stop].max() + 1e-9)), 1)
        out.append(h)
    return out


def read_drum_stem(song_folder):
    """The whole drum stem of a song folder (no other stem is read)."""
    return sf.read(Path(song_folder) / "stems" / "drums.flac", dtype="float32", always_2d=True)[0]


def summary(hits):
    kinds = sorted(set(h["kind"] for h in hits))
    return dict(
        attacks=len(hits),
        by_kind={k: sum(h["kind"] == k for h in hits) for k in kinds},
        clean={k: sum(h["kind"] == k and h["clean"] for h in hits) for k in kinds},
    )


def main(song_folders):
    for folder in song_folders:
        folder = Path(folder)
        song_id = json.load(open(folder / "song.json"))["id"]
        hits = detect_hits(read_drum_stem(folder))
        out = ROOT / "work/08_concert_drummer" / song_id
        out.mkdir(parents=True, exist_ok=True)
        json.dump(
            dict(song=song_id, **summary(hits), hits=hits), open(out / "hits.json", "w"), indent=0
        )
        print(song_id, summary(hits), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
