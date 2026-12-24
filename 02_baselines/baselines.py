"""The three references, at the same exit (tA) and arrival (tB) as our systems (choice.json, written by 10_choosing).

  C     (CUT): A until tA, then B from tB; only a 5 ms linear join against the click.
  X     (XF):  8 s equal-power crossfade, A continuing after tA, B starting at tB.
  Xplus (XF+): 16 beats of A and of B stretched onto one common grid, three bands faded separately,
               lows swapped in the middle (details in README.md).

Usage (from the root folder):
  python 02_baselines/baselines.py --songs work/songs --pairs work/pairs --pair song18-song22 [--pair A-B ...]
  → work/pairs/<A>-<B>/02_baselines/{C,X,Xplus}_s<k>.wav (one set per exit kept) and baselines.json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT / "10_choosing")]
from audio import SR, rubberband_warp

# ---- settings
BEFORE_S = 8.0  # A before the exit in each clip
AFTER_S = 8.0  # B after the end of the transition
CROSSFADE_S = 8.0  # length of X
JOIN = int(0.005 * SR)  # 5 ms linear join against clicks
XPLUS_BEATS = 16  # X+ spans 16 beats (4 bars of A)
XPLUS_MAX_TEMPO_GAP = 0.10  # above 10 % tempo gap, X+ does not stretch
LOW_HZ, HIGH_HZ = 200, 2500  # X+ band edges
PEAK_MAX = 0.891  # a clip whose peak exceeds 0.891 (−1 dBFS) is scaled down to it


def segment(song, t0, t1):
    """The full mix between t0 and t1 (s), zero-padded outside the song."""
    x = song.mix()
    a, b = int(round(t0 * SR)), int(round(t1 * SR))
    out = np.zeros((b - a, 2), np.float32)
    s0, s1 = max(a, 0), min(b, len(x))
    if s1 > s0:
        out[s0 - a : s1 - a] = x[s0:s1]
    return out


def voice_share(song, t0, t1):
    """The share of time the voice sings between t0 and t1 (50 ms grid), and the grid itself."""
    va = song.voice_active
    i0, i1 = int(t0 / 0.05), int(np.ceil(t1 / 0.05))
    v = va[max(0, i0) : min(len(va), i1)]
    return (float(v.mean()) if len(v) else 0.0), v


def three_bands(x):
    """Lows (< 200 Hz), mids (the rest), highs (> 2,500 Hz), zero-phase Butterworth of order 4."""
    lo = sosfiltfilt(butter(4, LOW_HZ, "lowpass", fs=SR, output="sos"), x, axis=0)
    hi = sosfiltfilt(butter(4, HIGH_HZ, "highpass", fs=SR, output="sos"), x, axis=0)
    return lo.astype(np.float32), (x - lo - hi).astype(np.float32), hi.astype(np.float32)


def ramp(u, a, b, rising):
    """A ramp 0 → 1 (rising) or 1 → 0 between a and b (u in 0..1), equal power."""
    w = np.clip((u - a) / max(b - a, 1e-9), 0, 1)
    return np.sin(np.pi / 2 * w) if rising else np.cos(np.pi / 2 * w)


def hard_cut(A, B, tA, tB):
    """C: A stops at tA, B starts at tB."""
    a = segment(A, tA - BEFORE_S, tA + JOIN / SR)
    b = segment(B, tB, tB + AFTER_S)
    n = int(round(BEFORE_S * SR))

    w = np.linspace(0, 1, JOIN, dtype=np.float32)[:, None]
    out = np.concatenate([a[:n], b])
    out[n : n + JOIN] = a[n : n + JOIN] * (1 - w) + b[:JOIN] * w
    return out, dict(zone_start_s=BEFORE_S, zone_end_s=BEFORE_S, overlap_s=0.0, max_stretch_pct=0.0)


def crossfade(A, B, tA, tB):
    """X: 8 s equal-power crossfade, A continuing after tA, B starting at tB."""
    n = int(round(CROSSFADE_S * SR))
    a = segment(A, tA - BEFORE_S, tA + CROSSFADE_S)
    b = segment(B, tB, tB + CROSSFADE_S + AFTER_S)
    t = np.arange(n) / n

    out = np.zeros((int(round(BEFORE_S * SR)) + n + int(round(AFTER_S * SR)), 2), np.float32)
    k = int(round(BEFORE_S * SR))
    out[:k] = a[:k]
    out[k : k + n] = (
        a[k : k + n] * np.cos(np.pi / 2 * t)[:, None] + b[:n] * np.sin(np.pi / 2 * t)[:, None]
    )
    out[k + n :] = b[n : n + len(out) - k - n]

    return out, dict(
        zone_start_s=BEFORE_S,
        zone_end_s=BEFORE_S + CROSSFADE_S,
        overlap_s=CROSSFADE_S,
        max_stretch_pct=0.0,
        overlap_in_A=[tA, tA + CROSSFADE_S],
        overlap_in_B=[tB, tB + CROSSFADE_S],
    )


def beat_matched_spans(A, B, tA, tB):
    """X+, step 1: 16 beats of A from tA and of B from tB, stretched onto one grid whose period moves from A's to B's."""
    TA, TB = A.beats, B.beats
    ia = int(np.argmin(np.abs(TA - tA)))
    ib = int(np.argmin(np.abs(TB - tB)))
    N = XPLUS_BEATS
    a_t = TA[ia : ia + N + 1].copy()
    b_t = TB[ib : ib + N + 1].copy()
    a_t[0], b_t[0] = tA, tB
    pA, pB = float(np.median(np.diff(a_t))), float(np.median(np.diff(b_t)))
    gap = pB / pA - 1
    note = {}

    if abs(gap) <= XPLUS_MAX_TEMPO_GAP:
        p = pA + (pB - pA) * (np.arange(N) + 0.5) / N
        g = np.r_[0.0, np.cumsum(p)]
        xa = rubberband_warp(segment(A, a_t[0], a_t[-1]), a_t, g)
        xb = rubberband_warp(segment(B, b_t[0], b_t[-1]), b_t, g)
        ea = float(np.max(np.abs(np.diff(g) / np.diff(a_t) - 1)))
        eb = float(np.max(np.abs(np.diff(g) / np.diff(b_t) - 1)))
        L = float(g[-1])
        end_B = float(b_t[-1])
        note["tempo"] = (
            f"matched: grid of {N} beats, period {pA:.4f} → {pB:.4f} s; "
            f"max stretch A {100 * ea:.1f} %, B {100 * eb:.1f} %"
        )
    else:
        # tempos too far apart: nothing is stretched, only tA and tB coincide
        L = float(a_t[-1] - a_t[0])
        xa = segment(A, tA, tA + L)
        xb = segment(B, tB, tB + L)
        ea = eb = 0.0
        end_B = tB + L
        note["tempo"] = (
            f"NOT matched: tempo gap {100 * gap:+.1f} % (> 10 %, rule 5); "
            f"4 bars of A ({L:.2f} s), only the first beats tA and tB aligned"
        )

    return xa, xb, pA, pB, L, end_B, ea, eb, gap, a_t, note


def crossfade_plus(A, B, tA, tB):
    """X+, step 2: three bands; B's highs come in over the first half, the mids cross over the whole length,
    the lows are swapped in the middle over one beat, A's highs leave over the second half."""
    xa, xb, pA, pB, L, end_B, ea, eb, gap, a_t, note = beat_matched_spans(A, B, tA, tB)
    n = len(xa) if len(xa) == len(xb) else min(len(xa), len(xb))
    xa, xb = xa[:n], xb[:n]
    u = np.arange(n) / n
    half_beat = (pA + pB) / 2 / (2 * L)

    la, ma, ha = three_bands(xa)
    lb, mb, hb = three_bands(xb)
    ga = dict(
        lo=ramp(u, 0.5 - half_beat, 0.5 + half_beat, False),
        mi=ramp(u, 0, 1, False),
        hi=ramp(u, 0.5, 1, False),
    )
    gb = dict(
        lo=ramp(u, 0.5 - half_beat, 0.5 + half_beat, True),
        mi=ramp(u, 0, 1, True),
        hi=ramp(u, 0, 0.5, True),
    )
    z = (
        la * ga["lo"][:, None]
        + ma * ga["mi"][:, None]
        + ha * ga["hi"][:, None]
        + lb * gb["lo"][:, None]
        + mb * gb["mi"][:, None]
        + hb * gb["hi"][:, None]
    )

    before = segment(A, tA - BEFORE_S, tA)
    after = segment(B, end_B, end_B + AFTER_S)
    w = np.linspace(0, 1, JOIN, dtype=np.float32)[:, None]
    z[-JOIN:] = z[-JOIN:] * (1 - w) + after[:JOIN] * w
    # B's first 5 ms after the zone are both in the join and kept
    out = np.concatenate([before, z.astype(np.float32), after])

    return out, dict(
        zone_start_s=BEFORE_S,
        zone_end_s=BEFORE_S + n / SR,
        overlap_s=n / SR,
        max_stretch_pct=round(100 * max(ea, eb), 2),
        overlap_in_A=[tA, float(a_t[-1])],
        overlap_in_B=[tB, end_B],
        tempo_gap_pct=round(100 * gap, 2),
        **note,
    )


def place_rules(A, B, tA, tB, info, system):
    """Rules 1–3 hold by construction of the cut points (10_choosing); rules 5 (stretch) and 6 (phrases) are measured."""
    r = {
        "1_phrase_end_on_a_downbeat": True,
        "2_arrival_within_10_s_no_word_cut": True,
        "3_outside_replayed_passages": True,
        "5_max_stretch_10_pct": info.get("max_stretch_pct", 0) <= 10.0,
    }
    r["2_start_of_B_before_arrival_not_played_s"] = round(max(0.0, tB - float(B.downbeats[0])), 2)

    if system == "C":
        r["6_no_phrase_of_A_cut"] = True
        r["6_voice_of_B_not_under_A"] = True
    else:
        a0, a1 = info["overlap_in_A"]
        b0, b1 = info["overlap_in_B"]
        pa, va = voice_share(A, a0, a1)
        pb, vb = voice_share(B, b0, b1)
        m = min(len(va), len(vb))

        r["6_no_phrase_of_A_cut"] = pa == 0.0
        r["6_voice_of_A_active_in_overlap_pct"] = round(100 * pa, 1)
        r["6_voice_of_B_not_under_A"] = not bool(np.any(va[:m] & vb[:m])) if m else True

    return r


SYSTEMS = {"C": hard_cut, "X": crossfade, "Xplus": crossfade_plus}


def render_all(A, B, exits, tB):
    """C, X, X+ at each exit: {name: (audio, manifest entry)}."""
    out = {}
    for k, tA in enumerate(exits, 1):
        for name, f in SYSTEMS.items():
            y, info = f(A, B, float(tA), float(tB))
            pk = float(np.abs(y).max())
            y = y * (PEAK_MAX / pk) if pk > PEAK_MAX else y

            out[f"{name}_s{k}"] = (
                y,
                dict(
                    system=name,
                    exit=k,
                    exit_s=float(tA),
                    arrival_s=float(tB),
                    seconds=round(len(y) / SR, 3),
                    peak_before_scaling=round(pk, 3),
                    rules=place_rules(A, B, float(tA), float(tB), info, name),
                    info={k_: v for k_, v in info.items() if not isinstance(v, (list, dict))},
                ),
            )

    return out


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--songs", default=str(ROOT / "work/songs"))
    p.add_argument("--pairs", default=str(ROOT / "work/pairs"))
    p.add_argument(
        "--pair",
        action="append",
        required=True,
        help="A-B, may be repeated (its choice.json must exist)",
    )
    a = p.parse_args()

    from song import load_song

    for key in a.pair:
        c = json.load(open(Path(a.pairs) / key / "choice.json"))
        if not c.get("feasible"):
            print(f"{key}: no feasible cut points in choice.json, nothing rendered")
            continue

        A, B = load_song(Path(a.songs) / c["a"]), load_song(Path(a.songs) / c["b"])
        d = Path(a.pairs) / key / "02_baselines"
        d.mkdir(parents=True, exist_ok=True)
        manifest = {}
        for name, (y, m) in render_all(
            A, B, [e["exit_s"] for e in c["exits"]], c["arrival_s"]
        ).items():
            sf.write(d / f"{name}.wav", y, SR, subtype="FLOAT")
            manifest[f"{name}.wav"] = m

        json.dump(
            manifest, open(d / "baselines.json", "w"), indent=1, ensure_ascii=False, default=float
        )
        print(f"{key}: {len(manifest)} clips → {d}")


if __name__ == "__main__":
    main()
