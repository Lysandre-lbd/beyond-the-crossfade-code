"""The three reference transitions of the study, at the same cut points as every other system (exit of A at tA, arrival in B at tB).

Source audio: the full mix of each song (sum of its four stems).
  C  (hard cut):       A up to tA, then B from tB; a 5 ms linear join against the click.
  X  (8 s crossfade):  A fades out from tA (cos) while B fades in from tB (sin): equal power, no beat alignment.
  X+ (DJ-style fade):  16 beats of A from tA and of B from tB, warped by Rubber Band onto a common grid whose period moves
                       from A's to B's (no stretch if the tempo gap is over 10 %); three bands (200 Hz, 2,500 Hz) with their
                       own equal-power ramps, basses swapped in the middle within one beat; then B alone.
`before` and `after`: seconds of A before the exit and of B after the transition (8 s each by default).
"""

import subprocess
import tempfile

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

SR = 44100
FADE_S = 8.0  # X: 8 s crossfade
JOIN = int(0.005 * SR)  # 5 ms join at a cut
GRID_BEATS = 16  # X+: 16 beats
MAX_TEMPO_GAP = 0.10  # X+: no stretching above a 10 % tempo gap (rule 5 of placement_rules)
LOW_HZ, HIGH_HZ = 200, 2500  # X+: band edges
VOICE_HOP_S = 0.05


def segment(song, t0, t1):
    """mix between t0 and t1 (s), zeros outside the song."""
    x = song.mix()
    a, b = int(round(t0 * SR)), int(round(t1 * SR))
    out = np.zeros((b - a, 2), np.float32)
    s0, s1 = max(a, 0), min(b, len(x))
    if s1 > s0:
        out[s0 - a : s1 - a] = x[s0:s1]
    return out


def voice_share(song, t0, t1):
    """share of time with an active voice between t0 and t1 (50 ms grid), and the flags."""
    va = song.voice_active
    i0, i1 = int(t0 / VOICE_HOP_S), int(np.ceil(t1 / VOICE_HOP_S))
    v = va[max(0, i0) : min(len(va), i1)]
    return (float(v.mean()) if len(v) else 0.0), v


def bands(x):
    lo = sosfiltfilt(butter(4, LOW_HZ, "lowpass", fs=SR, output="sos"), x, axis=0)
    hi = sosfiltfilt(butter(4, HIGH_HZ, "highpass", fs=SR, output="sos"), x, axis=0)
    return lo.astype(np.float32), (x - lo - hi).astype(np.float32), hi.astype(np.float32)


def ramp(u, a, b, rising):
    """0 -> 1 (rising) or 1 -> 0 between a and b (u in 0..1), equal power."""
    w = np.clip((u - a) / max(b - a, 1e-9), 0, 1)
    return np.sin(np.pi / 2 * w) if rising else np.cos(np.pi / 2 * w)


def warp(x, src_t, dst_t):
    """Bring x (the audio from src_t[0] to src_t[-1], stereo) onto the times dst_t with Rubber Band R3 (no transposition)."""
    src_t = np.asarray(src_t, float)
    dst_t = np.asarray(dst_t, float)
    L = float(dst_t[-1] - dst_t[0])
    n = int(round(L * SR))
    ratio = np.diff(dst_t) / np.maximum(np.diff(src_t), 1e-9)
    if np.all(np.abs(ratio - 1) < 0.0015) and abs(L - (src_t[-1] - src_t[0])) < 0.004:
        return np.pad(x, ((0, max(0, n - len(x))), (0, 0)))[:n].astype(np.float32)
    with tempfile.TemporaryDirectory() as td:
        sf.write(f"{td}/i.wav", x, SR, subtype="FLOAT")
        with open(f"{td}/m.txt", "w") as f:
            last = (-1, -1)
            for p, q in zip(src_t, dst_t):
                a, c = int(round((p - src_t[0]) * SR)), int(round((q - dst_t[0]) * SR))
                if a > 0 and c > 0 and a > last[0] and c > last[1]:
                    f.write(f"{a} {c}\n")
                    last = (a, c)
        cmd = [
            "rubberband",
            "-q",
            "-3",
            "-D",
            f"{L:.6f}",
            "-M",
            f"{td}/m.txt",
            f"{td}/i.wav",
            f"{td}/o.wav",
        ]
        r = subprocess.run(cmd, check=True, capture_output=True, text=True)
        if "WARNING" in (r.stderr or "") or "NaN" in (r.stderr or ""):
            raise RuntimeError("rubberband: " + r.stderr.strip()[:300])
        y = sf.read(f"{td}/o.wav", dtype="float32", always_2d=True)[0]
    return np.pad(y, ((0, max(0, n - len(y))), (0, 0)))[:n]


def hard_cut(A, B, tA, tB, before=8.0, after=8.0):
    """C: A up to tA, then B from tB. A, B: the two Songs; tA, tB: exit in A and arrival in B (s); before, after: s of A before and of B after the transition. Returns (audio, info)."""
    a = segment(A, tA - before, tA + JOIN / SR)
    b = segment(B, tB, tB + after)
    n = int(round(before * SR))
    w = np.linspace(0, 1, JOIN, dtype=np.float32)[:, None]
    out = np.concatenate([a[:n], b])
    out[n : n + JOIN] = a[n : n + JOIN] * (1 - w) + b[:JOIN] * w
    return out, dict(zone_start_s=before, zone_end_s=before, overlap_s=0.0, max_stretch_pct=0.0)


def crossfade(A, B, tA, tB, before=8.0, after=8.0):
    """X: 8 s equal-power crossfade from tA in A to tB in B. Same arguments and return as hard_cut."""
    n = int(round(FADE_S * SR))
    a = segment(A, tA - before, tA + FADE_S)
    b = segment(B, tB, tB + FADE_S + after)
    t = np.arange(n) / n
    out = np.zeros((int(round(before * SR)) + n + int(round(after * SR)), 2), np.float32)
    k = int(round(before * SR))
    out[:k] = a[:k]
    out[k : k + n] = (
        a[k : k + n] * np.cos(np.pi / 2 * t)[:, None] + b[:n] * np.sin(np.pi / 2 * t)[:, None]
    )
    out[k + n :] = b[n : n + len(out) - k - n]
    return out, dict(
        zone_start_s=before,
        zone_end_s=before + FADE_S,
        overlap_s=FADE_S,
        max_stretch_pct=0.0,
        overlap_in_A=[tA, tA + FADE_S],
        overlap_in_B=[tB, tB + FADE_S],
    )


def dj_fade(A, B, tA, tB, before=8.0, after=8.0):
    """X+: 16 beats of A and of B blended on a common grid, in three bands. Same arguments and return as hard_cut."""
    # 1. 16 beats of each song from the exit / arrival points, on a common grid when the tempi are close.
    TA, TB = A.beats, B.beats
    ia = int(np.argmin(np.abs(TA - tA)))
    ib = int(np.argmin(np.abs(TB - tB)))
    N = GRID_BEATS
    a_t = TA[ia : ia + N + 1].copy()
    b_t = TB[ib : ib + N + 1].copy()
    a_t[0], b_t[0] = tA, tB
    pA, pB = float(np.median(np.diff(a_t))), float(np.median(np.diff(b_t)))
    gap = pB / pA - 1
    note = {}
    if abs(gap) <= MAX_TEMPO_GAP:
        p = pA + (pB - pA) * (np.arange(N) + 0.5) / N
        g = np.r_[0.0, np.cumsum(p)]
        xa = warp(segment(A, a_t[0], a_t[-1]), a_t, g)
        xb = warp(segment(B, b_t[0], b_t[-1]), b_t, g)
        ea = float(np.max(np.abs(np.diff(g) / np.diff(a_t) - 1)))
        eb = float(np.max(np.abs(np.diff(g) / np.diff(b_t) - 1)))
        L = float(g[-1])
        end_B = float(b_t[-1])
        note["tempo"] = (
            f"aligned: grid of {N} beats, period {pA:.4f} -> {pB:.4f} s; max stretch A {100 * ea:.1f} %, B {100 * eb:.1f} %"
        )
    else:
        L = float(a_t[-1] - a_t[0])
        xa = segment(A, tA, tA + L)
        xb = segment(B, tB, tB + L)
        ea = eb = 0.0
        end_B = tB + L
        note["tempo"] = (
            f"NOT aligned: tempo gap {100 * gap:+.1f} % (> 10 %, rule 5); 16 beats of A ({L:.2f} s), only tA and tB coincide"
        )
    # 2. Three bands, each with its own equal-power ramp; the basses swap within one beat around the middle.
    n = len(xa) if len(xa) == len(xb) else min(len(xa), len(xb))
    xa, xb = xa[:n], xb[:n]
    u = np.arange(n) / n
    half_beat = (pA + pB) / 2 / (2 * L)
    la, ma, ha = bands(xa)
    lb, mb, hb = bands(xb)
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
    # 3. A before, the blend, then B alone (a 5 ms join into B is computed but not used).
    before_audio = segment(A, tA - before, tA)
    after_audio = segment(B, end_B, end_B + after)
    w = np.linspace(0, 1, JOIN, dtype=np.float32)[:, None]
    z[-JOIN:] = z[-JOIN:] * (1 - w) + after_audio[:JOIN] * w
    out = np.concatenate([before_audio, z.astype(np.float32), after_audio])
    return out, dict(
        zone_start_s=before,
        zone_end_s=before + n / SR,
        overlap_s=n / SR,
        max_stretch_pct=round(100 * max(ea, eb), 2),
        overlap_in_A=[tA, float(a_t[-1])],
        overlap_in_B=[tB, end_B],
        tempo_gap_pct=round(100 * gap, 2),
        **note,
    )


TRANSITIONS = {"C": hard_cut, "X": crossfade, "Xplus": dj_fade}


def placement_rules(A, B, tA, tB, info, system):
    """Cut-point rules for this system: 1-3 hold by construction of the cut points; 5 (stretch) and 6 (phrases) are measured here."""
    r = {
        "1_exit_at_phrase_end_on_a_bar_start": True,
        "2_arrival_within_10_s_no_cut_word": True,
        "3_outside_most_replayed_passages": True,
        "5_stretch_at_most_10_pct": info.get("max_stretch_pct", 0) <= 10.0,
    }
    first_bar_B = float(B.bar_starts[0])
    r["2_start_of_B_skipped_s"] = round(max(0.0, tB - first_bar_B), 2)
    if system == "C":
        r["6_no_phrase_of_A_cut"] = True
        r["6_no_B_voice_under_A_voice"] = True
    else:
        a0, a1 = info["overlap_in_A"]
        b0, b1 = info["overlap_in_B"]
        pa, va = voice_share(A, a0, a1)
        pb, vb = voice_share(B, b0, b1)
        m = min(len(va), len(vb))
        r["6_no_phrase_of_A_cut"] = pa == 0.0
        r["6_A_voice_active_in_overlap_pct"] = round(100 * pa, 1)
        r["6_no_B_voice_under_A_voice"] = not bool(np.any(va[:m] & vb[:m])) if m else True
    return r
