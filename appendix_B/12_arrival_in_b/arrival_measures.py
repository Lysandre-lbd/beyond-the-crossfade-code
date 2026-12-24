"""Measures of the arrival in B for the three variants of this folder. None of these is a gate.

- the level jump at B's first beat (written by the gates of 11_selection, read here);
- the timbre slope at B's first beat: spectral centroid (octaves) of the second after minus the second before;
- the resemblance to the control (same cut points, same seed): log-mel correlation over the whole zone, over the arrival
  window and over what comes before it; 0.94 or more is the same clip (11_selection);
- the profile of the junction: level, low band (< 150 Hz) and high band (> 5 kHz) from 10 s before to 10 s after B's first
  beat, relative to A, summed up as "descent" (last second against the 2 s before) and "jump" (first second of B against it).

  python arrival_measures.py compare <pair dir> <arm> <control pair dir> <control arm> <control seed> [--before 4 --after 4]
      → <pair dir>/arrival_<arm>.json : one row per render of results_<arm>.json, and the control
  python arrival_measures.py profile <pair dir> <arm>
      → <pair dir>/arrival_profile_<arm>.json : the profile of each guide and of each final render
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [
    str(HERE),
    str(ROOT / "06_full_system"),
    str(ROOT / "10_choosing"),
    str(ROOT / "11_selection"),
]
from audio import SR  # noqa
from skeleton import CONTEXT_S, beat_time, write_json  # noqa
from gates import DUPLICATE_CORR, log_mel, mel_corr, zone_mel  # noqa
from pair_folder import read_pair_folder  # noqa

ARRIVAL_BEFORE_S = 4.0  # arrival window: 4 s before B's first beat ...
ARRIVAL_AFTER_S = 4.0  # ... to 4 s after
SLOPE_SECONDS = 1.0  # timbre slope: one second on each side
PROFILE_SR = 22050
PROFILE_HOP = int(0.1 * PROFILE_SR)  # one value every 0.1 s
PROFILE_FFT = 4096  # windows of 0.19 s
# the profile reads 12 s on each side of the junction, and keeps −10 s … +10 s
PROFILE_SPAN_S = 12.0
PROFILE_T = np.round(np.arange(-10, 10.0001, 0.1), 1)
PROFILE_SLICES = dict(before=(-4, -2), last_second=(-1, 0), first_second=(0, 1), after=(1, 4))
LOW_BAND_HZ, HIGH_BAND_HZ = 150, 5000


def b_first_beat_s(sk):
    """Where B's first beat falls in the render (s from its start): the 14 s of A, then quarter-beat qS of the zone grid."""
    Z = [float(z) for z in sk["info"]["Z_s"]]
    return CONTEXT_S + beat_time(np.asarray(Z), int(sk.get("qS") or 4 * (len(Z) - 1)))


def timbre_slope(y, t, seconds=SLOPE_SECONDS):
    """Spectral centroid (log2 Hz) of the `seconds` after t minus the `seconds` before, rounded to 0.001 octave."""

    def centroid(x):
        X = np.abs(np.fft.rfft(x.mean(1) * np.hanning(len(x))))
        fq = np.fft.rfftfreq(len(x), 1 / SR)
        return float(np.log2((X * fq).sum() / (X.sum() + 1e-9) + 1e-9))

    i = int(t * SR)
    n = int(seconds * SR)
    return round(centroid(y[i : i + n]) - centroid(y[i - n : i]), 3)


def resemblance_to_witness(y, witness, sk, t_b, before_s=ARRIVAL_BEFORE_S, after_s=ARRIVAL_AFTER_S):
    """Log-mel correlations of a render with its control: whole zone, arrival window around t_b, and from A's exit to the window."""
    info = sk["info"]
    return dict(
        zone=round(float(mel_corr(zone_mel(y, info), zone_mel(witness, info))), 3),
        arrival=round(
            float(
                mel_corr(
                    log_mel(y, t_b - before_s, t_b + after_s),
                    log_mel(witness, t_b - before_s, t_b + after_s),
                )
            ),
            3,
        ),
        before_arrival=round(
            float(
                mel_corr(
                    log_mel(y, CONTEXT_S, t_b - before_s),
                    log_mel(witness, CONTEXT_S, t_b - before_s),
                )
            ),
            3,
        ),
    )


# ---- the profile of the junction


def _power_mean_db(curve_db, a, b):
    """Mean power of a curve in dB over [a, b) seconds."""
    return float(10 * np.log10(np.mean(10 ** (curve_db[(PROFILE_T >= a) & (PROFILE_T < b)] / 10))))


def junction_profile(y, sr, junction_s):
    """Level, low band and high band around the junction, in dB relative to A (−10 s … −4 s), then for each band:
    before (−4 … −2 s), descent (last second − before), jump (first second of B − last second), after (1 … 4 s).
    """
    import librosa

    t0, t1 = junction_s - PROFILE_SPAN_S, junction_s + PROFILE_SPAN_S
    m = y[max(0, int(t0 * sr)) : int(t1 * sr)].mean(1)
    m = np.r_[np.zeros(max(0, -int(t0 * sr)), np.float32), m]
    if sr != PROFILE_SR:
        m = librosa.resample(m, orig_sr=sr, target_sr=PROFILE_SR)
    S = (
        np.abs(
            librosa.stft(
                m, n_fft=PROFILE_FFT, hop_length=PROFILE_HOP, win_length=PROFILE_FFT, center=True
            )
        )
        ** 2
    )
    fr = librosa.fft_frequencies(sr=PROFILE_SR, n_fft=PROFILE_FFT)
    tt = (
        librosa.frames_to_time(np.arange(S.shape[1]), sr=PROFILE_SR, hop_length=PROFILE_HOP)
        - PROFILE_SPAN_S
    )
    in_a = (tt >= -10) & (tt < -4)
    db = lambda p: 10 * np.log10(p + 1e-12)
    ref = lambda v: 10 * np.log10(np.mean(10 ** (v[in_a] / 10)))
    bands = dict(
        level=db(S.sum(0)), low=db(S[fr < LOW_BAND_HZ].sum(0)), high=db(S[fr > HIGH_BAND_HZ].sum(0))
    )
    out = {}
    for name, v in bands.items():
        curve = np.interp(PROFILE_T, tt, v - ref(v))
        z = {n: _power_mean_db(curve, *ab) for n, ab in PROFILE_SLICES.items()}
        out[name] = dict(
            before=round(z["before"], 1),
            descent=round(z["last_second"] - z["before"], 1),
            jump=round(z["first_second"] - z["last_second"], 1),
            after=round(z["after"], 1),
        )
    return out


# ---- command line


def _read(path):
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    if sr != SR:
        raise SystemExit(f"{path}: {sr} Hz, {SR} expected")
    return y


def compare(a):
    """Each render of the variant against the control of the given seed. A render is worth listening to only if it passes its gates
    and is not the control again at the arrival."""
    W, WW = Path(a.pair_dir), Path(a.witness_dir)
    sks, _, meta = read_pair_folder(W)
    res = json.load(open(W / f"results_{a.arm}.json"))
    wres = json.load(open(WW / f"results_{a.witness_arm}.json"))
    w = next(r for r in wres["renders"] if r["seed"] == a.witness_seed and r.get("file"))
    yw = _read(WW / f"final_{a.witness_arm}" / w["file"])
    rows = []
    for r in res["renders"]:
        if not r.get("file"):
            continue
        sk = sks[meta[r["id"]]["k"]]
        t_b = round(b_first_beat_s(sk), 3)
        y = _read(W / f"final_{a.arm}" / r["file"])
        c = resemblance_to_witness(y, yw, sk, t_b, a.before, a.after)
        rows.append(
            dict(
                id=r["id"],
                seed=r["seed"],
                passes=r["passes"],
                failed=r["failed"],
                b_first_beat_s=t_b,
                b_first_beat_jump_db=r.get("b_first_beat_jump_db"),
                timbre_slope_oct=timbre_slope(y, t_b),
                zone_corr_with_witness=c["zone"],
                arrival_corr_with_witness=c["arrival"],
                before_arrival_corr_with_witness=c["before_arrival"],
                end_of_extension_s=r.get("end_of_extension_s"),
                worth_listening=bool(r["passes"] and c["arrival"] < DUPLICATE_CORR),
            )
        )
    sk = sks[meta[rows[0]["id"]]["k"]] if rows else None
    witness = dict(
        id=w["id"],
        seed=w["seed"],
        passes=w["passes"],
        failed=w["failed"],
        b_first_beat_jump_db=w.get("b_first_beat_jump_db"),
        timbre_slope_oct=timbre_slope(yw, round(b_first_beat_s(sk), 3)) if sk else None,
    )
    write_json(
        dict(
            arrival_window_s=[-a.before, a.after],
            duplicate_corr=DUPLICATE_CORR,
            witness=witness,
            renders=rows,
        ),
        W / f"arrival_{a.arm}.json",
    )
    for r in rows:
        print(
            f"{r['id']}: {'passes' if r['passes'] else 'refused'} | jump at B's first beat {r['b_first_beat_jump_db']} dB (control {witness['b_first_beat_jump_db']}) | "
            f"slope {r['timbre_slope_oct']} | zone {r['zone_corr_with_witness']} | arrival {r['arrival_corr_with_witness']}"
        )
    return 0


def profile(a):
    W = Path(a.pair_dir)
    sks, _, meta = read_pair_folder(W)
    res = json.load(open(W / f"results_{a.arm}.json"))
    out = {}
    for k, sk in enumerate(sks):
        g = W / f"sk{k}_guide.wav"
        if g.exists():
            out[f"guide of skeleton {k}"] = junction_profile(_read(g), SR, b_first_beat_s(sk))
    for r in res["renders"]:
        if r.get("file"):
            out[r["id"]] = junction_profile(
                _read(W / f"final_{a.arm}" / r["file"]), SR, b_first_beat_s(sks[meta[r["id"]]["k"]])
            )
    write_json(out, W / f"arrival_profile_{a.arm}.json")
    for name, p in out.items():
        print(
            f"{name}: level descent {p['level']['descent']} dB, jump {p['level']['jump']} dB | low band descent {p['low']['descent']} dB, jump {p['low']['jump']} dB"
        )
    return 0


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compare")
    c.add_argument("pair_dir")
    c.add_argument("arm")
    c.add_argument("witness_dir")
    c.add_argument("witness_arm")
    c.add_argument("witness_seed", type=int)
    c.add_argument("--before", type=float, default=ARRIVAL_BEFORE_S)
    c.add_argument("--after", type=float, default=ARRIVAL_AFTER_S)
    p = sub.add_parser("profile")
    p.add_argument("pair_dir")
    p.add_argument("arm")
    a = ap.parse_args()
    return {"compare": compare, "profile": profile}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
