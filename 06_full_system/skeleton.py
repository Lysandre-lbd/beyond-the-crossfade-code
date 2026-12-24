"""The skeleton of the transition: a fixed montage of real stems that the generator later repaints.

A's tonal stems (bass, other) stop at the exit with a natural tail; A's drums go on alone, bar-aligned and uncut; the
tempo ramps from A's to B's; over the last 2 units before B's first beat, B's first bar (bass + other) is looped under
A's drums; then B enters whole on its first beat. The voices are kept apart: the repaint never receives a voice.
"""

import json
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve

from audio import SR, db_to_gain, level_between, level_db, level_db_native, limiter, warp_keep_level

# ---- settings

CONTEXT_S = 14.0  # real A before the zone, in the guide and in the final clip
AFTER_S = 16.0  # B rendered after the zone
EDGE = int(0.005 * SR)  # 5 ms edges when a per-beat state changes
A_KEYS = {"drums": "A_drums", "bass": "A_bass", "other": "A_other"}
B_KEYS = {"drums": "B_drums", "bass": "B_bass", "other": "B_other", "vocals": "B_voice"}

# The settings of the skeleton and of its repaint. "N2" is only the name of this set of settings.
N2 = dict(
    units=8,  # the zone is 8 units of 2 bars
    tempo="ramp_a_to_b",
    ramp_max=0.20,  # largest tempo ramp allowed
    ramp_bars=64,  # the ramp covers every unit before B
    loop=dict(
        type="loop_first_bar_of_b",
        units=2,
        label="B's first bar (bass + other), repeated over the last 2 units before its first beat",
    ),
    # "N": rise, plateau over A's drums, two descents (guide.noise_map)
    noise_map=dict(
        shape="N", edges=0.10, peak=0.80, loop_high=0.65, loop_low=0.30, rise_one_beat=True
    ),
    impose=dict(steps=[2, 4, 6], start_after_s=0.25),
    # text branches: B's prompt takes over around 50 % of the zone (generate.branch_weights)
    scheme="R50",
    final_fade_s=0.4,  # fade between skeleton and repaint at both ends of the zone
)

# Thresholds of the checks made on the skeleton.
HOLE_DB = -20.0  # a drop-out ("hole" in the names) = 0.5 s or more at −20 dB under A's median level
HOLE_MAX_S = 0.5
B_FOUND_MIN_CORR = 0.6  # B after the zone must be found back in B with at least this correlation
A_VOICE_SILENT_DB = -40.0  # A's voice over the 40 ms before the exit
B_VOICE_SILENT_DB = -35.0  # B's voice at the hand-over


# ---- small helpers


def beat_states_to_gain(states, Z, d, n, N):
    """Per-beat on/off states → per-sample gain with 5 ms edges. Beat q of unit j starts at Z[j] + (q % 4) · d[j] / 4."""
    bounds = np.array(
        [int(round((Z[q // 4] + (q % 4) * d[q // 4] / 4) * SR)) for q in range(4 * n)] + [N]
    )
    g = np.zeros(N, np.float32)
    for q in range(4 * n):
        g[bounds[q] : bounds[q + 1]] = states[q]

    w = 2 * EDGE
    if N > w:  # moving average over 10 ms, written into the middle of the array
        c = np.concatenate([[0.0], np.cumsum(g, dtype=np.float64)])
        gs = ((c[w:] - c[:-w]) / w).astype(np.float32)
        g2 = g.copy()
        g2[EDGE : EDGE + len(gs)] = gs
        g = g2

    return g[:, None]


def place(dst, x, i):
    """Add x into dst starting at sample i, clipped at both ends."""
    if i >= len(dst) or i + len(x) <= 0:
        return
    a = max(0, -i)
    m = min(len(x), len(dst) - i)
    dst[i + a : i + m] += x[a:m]


def beat_time(Z, q):
    """Time (s from the zone start) of quarter-beat q of the zone grid."""
    nz = len(Z) - 1
    q = min(int(q), 4 * nz)
    j = q // 4
    return float(Z[j] + (q % 4) * (Z[min(j + 1, nz)] - Z[j]) / 4) if j < nz else float(Z[nz])


def gate_end(info, qS):
    """B's first beat + 0.25 s: where the drop-out and level gates stop looking."""
    return beat_time([float(z) for z in info["Z_s"]], qS) + 0.25


# ---- playing A and B on the zone grid


def play_a(A, stem, program, b, Z, d):
    """Play pieces of one stem of A onto the zone grid.
    program[j] = [(source start s, length s, first quarter-beat, quarter-beats, forced restart)]; non-contiguous pieces
    are joined with 3 ms fades, then the whole is time-stretched so each piece lands on its grid position.
    """
    pieces, src, dst = [], [0.0], [0.0]
    end = None
    e3 = int(0.003 * SR)

    for j in range(b):
        for s0, L, q0, nq, st in program[j]:
            x = A.stems[stem][int(s0 * SR) : int(s0 * SR) + int(L * SR)].astype(np.float32).copy()
            if end is None or abs(s0 - end) > 0.002 or st:
                x[:e3] *= np.linspace(0, 1, e3)[:, None]
            if pieces and (abs(s0 - end) > 0.002 or st or pieces[-1][1]):
                pieces[-1][0][-e3:] *= np.linspace(1, 0, e3)[:, None]
            pieces.append((x, st))
            end = s0 + L
            src.append(src[-1] + len(x) / SR)
            jj = int(q0 // 4)
            dst.append(Z[jj] + (q0 + nq - 4 * jj) * d[jj] / 4)

    y = np.concatenate([m for m, _ in pieces])
    out = warp_keep_level(y, np.array(src), np.array(dst))
    N = int(round(Z[b] * SR))
    return np.pad(out, ((0, max(0, N - len(out))), (0, 0)))[:N]


def play_b(B, grid, after_s):
    """Play B from just before its entry, time-stretched onto the ramped zone grid, then at its own tempo.
    Returns (stems, sample offset in the zone, dst times)."""
    n, d, Z, mBk = grid["n"], grid["d"], grid["Z"], grid["mBk"]
    a_bar, a_t = grid["anchor"]
    j0 = max(0, min(int(np.floor(min(grid["first_b_unit"], a_bar))), n))
    tj0 = a_t + (j0 - a_bar) * mBk
    pre_s = min(mBk, max(0.0, tj0 - 0.05))
    s0 = tj0 - pre_s
    pre = d[min(j0, n - 1)] * pre_s / mBk

    src = [0.0, pre_s]
    dst = [0.0, pre]
    for j in range(j0, n):
        src.append(src[-1] + mBk)
        dst.append(dst[-1] + d[j])
    src.append(src[-1] + after_s + 4)
    dst.append(dst[-1] + after_s + 4)

    i0 = int(s0 * SR)
    L = int(src[-1] * SR) + SR
    off = int(round((Z[j0] - pre) * SR))
    out = {}

    for p_ in ("drums", "bass", "other", "vocals"):
        x = B.stems[p_][max(0, i0) : i0 + L].astype(np.float32)
        if i0 < 0:
            x = np.concatenate([np.zeros((-i0, 2), np.float32), x])
        ns = int(round(src[-1] * SR))
        x = np.pad(x, ((0, max(0, ns - len(x))), (0, 0)))[:ns]
        out[p_] = warp_keep_level(x, np.array(src), np.array(dst))

    return out, off, dst


def a_drums_program(A, tA, mA, n):
    """Which bars of A's drums to play under the zone, without any cut.
    A bar is "good" when its drums never drop 18 dB under A's mix level for 0.5 s or more. Take the run of good bars
    long enough for the zone that is closest to the exit; if none, loop the longest run (a multiple of 4 bars).
    """
    P = np.asarray(A.downbeats, float)
    i0 = int(np.argmin(np.abs(P - tA)))
    bl = float(np.median(np.diff(P[max(0, i0 - 8) : i0 + 9])))
    Ur = min((0.5, 1, 2, 4), key=lambda u: abs(np.log(mA / bl / u)))
    need = int(np.ceil(n * Ur))

    # reference level: median of A's mix over the 11 s before the exit
    mix = sum(A.stems.values()).mean(1)
    ref = float(
        np.median(
            [
                level_db_native(mix[i : i + SR // 2])
                for i in range(int((tA - 12) * SR), int((tA - 1) * SR), SR // 4)
            ]
        )
    )

    dr = A.stems["drums"].mean(1)
    w = int(0.1 * SR)
    h = w // 4
    good = []
    for i in range(len(P) - 1):
        a0, a1 = int(P[i] * SR), int(P[i + 1] * SR)
        run = best = 0
        for k in range(a0, max(a0 + 1, a1 - w), h):
            run = run + 1 if level_db_native(dr[k : k + w]) - ref < -18 else 0
            best = max(best, run)
        good.append(best * h / SR < 0.5)

    # runs of consecutive good bars
    runs, s = [], None
    for i, ok in enumerate(good + [False]):
        if ok and s is None:
            s = i
        if not ok and s is not None:
            runs.append((s, i))
            s = None

    long_runs = [(s, e) for s, e in runs if e - s >= need]
    if long_runs:
        s, e = min(long_runs, key=lambda r: min(abs(b - i0) for b in range(r[0], r[1] - need + 1)))
        b0 = min(range(s, e - need + 1), key=lambda b: abs(b - i0))
        seq = list(range(b0, b0 + need))
        rep = None
    else:
        cand = [(s, e) for s, e in runs if e - s >= 4]
        if not cand:
            return None, "A's drums: no passage of 4 bars without a cut"
        s, e = max(cand, key=lambda r: (r[1] - r[0], -min(abs(r[0] - i0), abs(r[1] - 1 - i0))))
        L = (e - s) // 4 * 4
        motif = list(range(s, s + L))
        seq = [motif[i % L] for i in range(need)]
        rep = dict(
            motif_bars=L,
            motif_source_s=[round(float(P[s]), 2), round(float(P[s + L]), 2)],
            times=round(need / L, 2),
        )

    # the pieces of A's drums to play in each unit of the zone
    program = {}
    for j in range(n):
        if Ur >= 1:
            u = int(Ur)
            program[j] = [
                (float(P[b]), float(P[b + 1] - P[b]), 4 * j + k * 4.0 / u, 4.0 / u, 0)
                for k, b in enumerate(seq[j * u : (j + 1) * u])
            ]
        else:
            b = seq[j // 2]
            L_ = float(P[b + 1] - P[b]) / 2
            program[j] = [(float(P[b]) + (j % 2) * L_, L_, 4 * j, 4.0, 0)]

    desc = dict(
        source_bars=[int(b) for b in seq],
        source_start_s=round(float(P[seq[0]]), 2),
        exit_s=round(float(tA), 2),
        offset_from_exit_bars=int(seq[0] - i0),
        passage_s=[round(float(P[s]), 2), round(float(P[e]), 2)],
        bars_per_unit=Ur,
        repeated=rep,
        jumps=sum(1 for a_, b_ in zip(seq[:-1], seq[1:]) if b_ != a_ + 1),
    )
    return program, desc


def tonal_tail(x, bar):
    """The tail of the last note of one tonal stem of A: up to the first onset after 60 ms (at most one bar), plus a
    quarter bar of half-cosine release."""
    import librosa

    nb = min(len(x), int(1.25 * bar * SR))
    if nb < int(0.2 * SR):
        return np.zeros((0, 2), np.float32), 0.0

    m = librosa.resample(x[:nb].mean(1).astype(np.float32), orig_sr=SR, target_sr=22050)
    on = librosa.onset.onset_detect(y=m, sr=22050, hop_length=256, units="time", backtrack=True)
    tc = min(next((float(u) for u in on if u > 0.06), bar), bar)
    ic = int(tc * SR)
    r = int(bar / 4 * SR)
    L = min(len(x), ic + r)

    env = np.ones(L, np.float32)
    k = np.arange(ic, L) - ic
    env[ic:L] = 0.5 + 0.5 * np.cos(np.pi * k / r)
    return (x[:L].astype(np.float32) * env[:, None]), tc


def choose_unit(A, tA, mB, target_s):
    """A's unit (0.5, 1, 2 or 4 bars) and B's matching unit, so that the zone unit is closest to the target.
    Returns (A unit in bars, A unit in s, B bars per unit, B unit in s)."""
    mA0 = A.local_bar(tA - 8)
    best = None
    for U in (0.5, 1.0, 2.0, 4.0):
        mA = mA0 * U
        k = min((0.25, 0.5, 1.0, 2.0, 4.0), key=lambda q: abs(np.log(mA / (q * mB))))
        mz = k * mB
        sc = abs(np.log(mz / target_s))
        if best is None or sc < best[0]:
            best = (sc, U, mA, k, mz)
    return best[1:]


# ---- the grid and the render of the skeleton


def grid_n(A, B, tA, tB, n, qS, mA, mB, k, settings):
    """The zone grid: A's drums go on alone until quarter-beat qS, where B enters on its first beat; the tempo ramps
    from A's unit to B's over the units before B. Returns (grid, None) or (None, reason).
    tA: A's exit (s); tB: B's downbeat nearest the arrival (s); n: units in the zone; qS: quarter-beat of the zone
    grid (4 per unit) where B's first beat falls; mA: A's unit (s); mB: B's bar (s); k: B bars per unit."""
    mBk = k * mB
    T = 4 * n
    b = n
    if tA + n * mA + 2 > A.duration:
        return None, "A ends before the end of the zone"

    M = {
        x: np.zeros(T + 4)
        for x in ("A_drums", "A_bass", "A_other", "B_drums", "B_bass", "B_other", "B_voice")
    }
    for x in ("B_drums", "B_bass", "B_other", "B_voice"):
        M[x][T:] = 1
    for x in A_KEYS.values():
        M[x][:T] = 1
    if not (8 <= qS <= T):
        return None, "B's first beat outside the zone"
    M["A_bass"][:] = 0
    M["A_other"][:] = 0
    M["A_drums"][qS:] = 0
    for x in ("B_bass", "B_other", "B_drums"):
        M[x][qS:] = 1

    # B starts on its first beat, exactly at quarter-beat qS
    anchor = (qS / 4, float(B.downbeats[0]))
    first_b = (
        min(
            [
                q
                for q in range(T)
                if any(M[x][q] for x in ("B_drums", "B_bass", "B_other", "B_voice"))
            ]
            or [T]
        )
        // 4
    )
    e = min(first_b, b)

    f = mBk / mA
    rmax = float(settings["ramp_max"])
    rbars = int(settings["ramp_bars"])
    if abs(f - 1) > rmax:
        return None, (
            f"tempo ramp over {rmax * 100:.0f} % "
            f"(A unit {mA:.3f} s → B unit {mBk:.3f} s: {(f - 1) * 100:+.1f} %)"
        )
    Rr = min(rbars if n > 4 else 2, e)
    if Rr < 1:
        return None, "no room for the tempo ramp"

    # geometric ramp of unit lengths
    d = [mA] * (e - Rr) + [mA * f ** ((i + 1) / Rr) for i in range(Rr)] + [mBk] * (n - e)

    program = {j: [(tA + j * mA, mA, 4 * j, 4.0, 0)] for j in range(b)}
    return (
        dict(
            tA=tA,
            tB=tB,
            n=n,
            b=b,
            d=d,
            anchor=anchor,
            mA=mA,
            mBk=mBk,
            k=k,
            M=M,
            program=program,
            first_b_unit=first_b,
            e=e,
            ramp_pct=round((f - 1) * 100, 1),
            ramp_units=Rr,
        ),
        None,
    )


def render_n(A, B, grid, before_s=CONTEXT_S, after_s=AFTER_S):
    """Render the skeleton on its grid. Returns (full sound, info, instrumental zone, voice of the zone,
    (B instrumental after the zone, B voice after the zone), drums-only zone)."""
    n, b, d = grid["n"], grid["b"], grid["d"]
    Z = np.concatenate([[0], np.cumsum(d)])
    grid["Z"] = Z
    N = int(round(Z[-1] * SR))
    M = grid["M"]
    tA = grid["tA"]
    iA = int(tA * SR)
    mixA = sum(A.stems.values())
    mixB = sum(B.stems.values())
    Zs = lambda x: int(round(x * SR))

    # B is matched to A's loudness: median of 1 s levels every 2 s (20 s from both ends
    # excluded), difference clipped to ±3 dB
    loud = lambda x: float(
        np.median(
            [level_db_native(x[i : i + SR]) for i in range(20 * SR, len(x) - 20 * SR, 2 * SR)]
        )
    )
    gB = db_to_gain(float(np.clip(loud(mixA) - loud(mixB), -3, 3)))

    Ap = {x: play_a(A, x, grid["program"], b, Z, d) for x in ("bass", "other")}
    prog_drums, drums_desc = a_drums_program(A, tA, grid["mA"], b)
    if prog_drums is None:
        return None, drums_desc, None, None, None, None
    Ap["drums"] = play_a(A, "drums", prog_drums, b, Z, d)

    # borrowed drums brought to the level of A's real drums at the exit (±12 dB)
    if drums_desc["offset_from_exit_bars"] != 0 or drums_desc["repeated"]:
        P_ = np.asarray(A.downbeats, float)
        nb_ = int(float(np.median(np.diff(P_[(P_ > tA - 20) & (P_ < tA + 1)]))) * SR)
        real_ = level_db_native(A.stems["drums"][max(0, iA - nb_) : iA])
        borrowed_ = level_db_native(Ap["drums"][:nb_])
        g_ = float(np.clip(real_ - borrowed_, -12, 12))
        Ap["drums"] = Ap["drums"] * np.float32(10 ** (g_ / 20))
        drums_desc = dict(
            drums_desc,
            gain_db=round(g_, 2),
            real_a_last_bar_db=round(real_, 2),
            borrowed_first_bar_db=round(borrowed_, 2),
        )

    NA = Zs(Z[b])
    Asum = np.zeros((N, 2), np.float32)
    Adrums = np.zeros((N, 2), np.float32)
    Adrums[:NA] += Ap["drums"] * beat_states_to_gain(M["A_drums"], Z, d, n, N)[:NA]
    Asum[:NA] += Adrums[:NA]
    # states at 0: nothing (the tail comes next)
    for x in ("bass", "other"):
        Asum[:NA] += Ap[x] * beat_states_to_gain(M[A_KEYS[x]], Z, d, n, N)[:NA]

    tails = {}
    for x in ("bass", "other"):
        q_, tc_ = tonal_tail(Ap[x][:NA], d[0] / grid["k"])
        Asum[: len(q_)] += q_
        tails[x] = round(tc_, 3)

    Bf, off, _ = play_b(B, grid, after_s)
    LB = N + int(after_s * SR)
    Binst = np.zeros((LB, 2), np.float32)
    Bvox = np.zeros((LB, 2), np.float32)
    Bdrums = np.zeros((LB, 2), np.float32)
    for x in ("drums", "bass", "other", "vocals"):
        y = np.zeros((LB, 2), np.float32)
        place(y, Bf[x] * gB, off)
        gz = np.ones((LB, 1), np.float32)
        gz[:N] = beat_states_to_gain(M[B_KEYS[x]], Z, d, n, N)
        (Bvox if x == "vocals" else Binst)[:] += y * gz
        if x == "drums":
            Bdrums[:] += y * gz

    nbefore = int(before_s * SR)
    before = mixA[iA - nbefore : iA].astype(np.float32).copy()
    # kept apart: the repaint NEVER receives a voice
    instr = Asum + Binst[:N]
    voice = Bvox[:N]
    after_i = Binst[N:]
    after_v = Bvox[N:]
    drums = Adrums + Bdrums[:N]
    out = np.concatenate([before, instr + voice, after_i + after_v])
    end_s = before_s + N / SR

    info = dict(
        exit_a_s=round(tA, 2),
        entry_b_s=round(grid["tB"], 2),
        start_s=before_s,
        end_s=round(end_s, 2),
        switch_s=round(before_s + Z[b], 2),
        zone_unit_s=round(float(d[-1]), 3),
        gain_b_db=round(float(20 * np.log10(gB)), 1),
        scale_B=float(gB),
        tA=tA,
        tB=grid["tB"],
        N=N,
        Z_s=[float(u) for u in Z],
        a_tail_s=tails,
        a_drums=drums_desc,
        k=grid["k"],
        ramp_pct=grid["ramp_pct"],
        ramp_units=grid["ramp_units"],
        unit_a_s=float(grid["mA"]),
        unit_b_s=float(grid["mBk"]),
    )
    return out, info, instr, voice, (after_i, after_v), drums


# ---- the pair layer: loop of B's first bar, checks, build


def loop_first_bar_of_b(B, info, kq, qS, loop):
    """B's first bar (bass + other), repeated over the last units before B's first beat, stretched bar by bar onto the
    zone grid, at B's gain. Returns (signal, first quarter-beat) or (None, reason)."""
    Z = np.asarray(info["Z_s"], float)
    N = int(info["N"])
    U = int(loop["units"])
    q0 = qS - 4 * U
    if q0 < 4:
        return None, f"loop: less than one unit of drums alone before the {U} units of B"
    if kq < 1 or abs(kq - round(kq)) > 1e-6:
        return None, f"loop: a unit of {kq} bar(s) of B, not a whole number"

    kq = int(round(kq))
    dst = [
        float(Z[j] + i * (Z[j + 1] - Z[j]) / kq) for j in range(q0 // 4, qS // 4) for i in range(kq)
    ] + [float(Z[qS // 4])]

    P = np.asarray(B.downbeats, float)
    tonal = (B.stems["bass"] + B.stems["other"]).astype(np.float32)
    nb = len(dst) - 1
    e3 = int(0.003 * SR)
    a0, a1 = int(P[0] * SR), int(P[1] * SR)
    x1 = tonal[a0:a1].copy()
    x1[:e3] *= np.linspace(0, 1, e3)[:, None]
    x1[-e3:] *= np.linspace(1, 0, e3)[:, None]

    x = np.concatenate([x1] * nb)
    src = [i * len(x1) / SR for i in range(nb + 1)]
    y = warp_keep_level(x, np.array(src), np.array(dst) - dst[0]) * float(info["scale_B"])
    f5 = int(0.005 * SR)
    y[:f5] *= np.linspace(0, 1, f5)[:, None]
    y[-f5:] *= np.linspace(1, 0, f5)[:, None]

    out = np.zeros((N, 2), np.float32)
    i0 = int(round(dst[0] * SR))
    L = min(len(y), N - i0)
    out[i0 : i0 + L] = y[:L]
    return out, q0


def where_b_resumes(y, info, B):
    """Which instant of B is playing 0.5 s after the zone, by normalised cross-correlation
    of 3 s of the render against B's mix. Returns (time in B, correlation)."""
    mixB = sum(B.stems.values()).mean(1).astype(np.float32)
    nA = int(CONTEXT_S * SR)
    N = info["N"]
    seg = y[nA + N + SR // 2 : nA + N + SR // 2 + 3 * SR].mean(1).astype(np.float64)
    g = info.get("tB", 0) + N / SR
    ref = mixB[0 : int((g + 43) * SR)].astype(np.float64)

    c = fftconvolve(ref, seg[::-1], "valid")
    cs = np.concatenate([[0.0], np.cumsum(ref**2)])
    e = np.sqrt(np.maximum(cs[len(seg) :] - cs[: -len(seg)], 1e-12)) * np.linalg.norm(seg)
    q = c / e
    j = int(np.argmax(q))
    return j / SR - 0.5, float(q[j])


def skeleton_hole(y, info, qS):
    """The longest drop-out (HOLE_DB under A's median level) from CONTEXT − 0.5 s to B's first beat + 0.25 s: a drop-out
    in the skeleton comes back in every seed. Returns (length s, start s from the zone start)."""
    mm = y.mean(1)
    ref = float(np.median([level_db(mm[i : i + SR // 2]) for i in range(2 * SR, 13 * SR, SR // 4)]))
    wn = int(0.1 * SR)
    hp = wn // 4
    run = best = 0
    start = None

    end = int((CONTEXT_S + float(gate_end(info, qS))) * SR)
    for i_ in range(int((CONTEXT_S - 0.5) * SR), min(len(mm) - wn, end), hp):
        run = run + 1 if level_db(mm[i_ : i_ + wn]) - ref < HOLE_DB else 0
        if run > best:
            best = run
            start = i_ / SR - CONTEXT_S - (run - 1) * hp / SR
    return best * hp / SR, start


def build_skeleton(A, B, tA, T, zones, settings=N2, voice_gate_lifted=False):
    """Build the skeleton for ONE exit of A (tA, s) and ONE arrival in B (T, s).
    zones: the [n, qS] to try in order (10_choosing zone_options). Returns (skeleton, None) or (None, reason); the skeleton carries its
    arrays in "_arrays" and "_drums"."""
    vA = A.stems["vocals"].mean(1).astype(np.float32)
    vB = B.stems["vocals"].mean(1).astype(np.float32)
    barB = 240.0 / B.tempo
    mB = B.local_bar(float(B.downbeats[0]) + 8)
    if not (
        level_between(vB, T - 0.2, T + 0.02) <= B_VOICE_SILENT_DB
        and level_between(vB, T - 0.04, T + 0.02) <= B_VOICE_SILENT_DB
    ):
        return None, (
            f"arrival at {T:.2f} s: B's voice not silent "
            f"({level_between(vB, T - 0.2, T + 0.02):.0f} dB over 0.22 s, "
            f"{level_between(vB, T - 0.04, T + 0.02):.0f} dB over 60 ms; threshold −35 dB)"
        )

    U, mA, kq, _ = choose_unit(A, tA, mB, 2 * barB)

    # lifted only by hand for a named exit, never by default
    if level_between(vA, tA - 0.04, tA) > A_VOICE_SILENT_DB and not voice_gate_lifted:
        return None, (
            f"A's voice still audible at the exit ({level_between(vA, tA - 0.04, tA):.1f} dB "
            "over the 40 ms before, threshold −40 dB)"
        )

    why = "no possible zone (zone_options)"
    for n, qS in zones:
        tB = float(B.downbeats[int(np.argmin(np.abs(B.downbeats - T)))])
        grid, why = grid_n(A, B, tA, tB, n, qS, mA, mB, kq, settings)
        if grid is None:
            continue
        y, info, instr, voice, after, drums = render_n(A, B, grid)
        if y is None:
            why = info
            continue

        Bi, Bv = after
        tR, q = where_b_resumes(y, info, B)
        ms = T - tR
        mz = info["zone_unit_s"]
        if q < B_FOUND_MIN_CORR:
            why = f"B after the zone not found (correlation {q:.2f})"
            continue
        # hand-over allowed from B's first beat
        if not (-0.05 <= ms <= 2.2 * mz):
            why = f"end of the repaint {ms:+.2f} s from the hand-over"
            continue

        ms = max(0.0, ms)
        m = int(ms * SR)
        if len(Bi) < m + 4 * SR or len(y) < int(CONTEXT_S * SR) + info["N"] + m + 4 * SR:
            why = "B too short after the zone"
            continue

        add_, q0_ = loop_first_bar_of_b(B, info, kq, qS, settings["loop"])
        if add_ is None:
            why = q0_
            continue

        instr = instr.copy()
        instr[: len(add_)] += add_
        y = y.copy()
        y[int(CONTEXT_S * SR) : int(CONTEXT_S * SR) + len(add_)] += add_
        info = dict(info, q_loop=int(q0_), loop=settings["loop"])

        y = limiter(y)[0]
        nbB = info["N"] / SR / barB
        info = {
            x: (float(v) if isinstance(v, (np.floating, np.integer)) else v)
            for x, v in info.items()
        }
        info.update(
            b_found_s=float(tR),
            b_found_corr=round(q, 3),
            m_s=round(float(ms), 3),
            arrival_s=T,
            final_fade_s=settings["final_fade_s"],
            unit_bars_a=U,
            zone_bars_b=round(float(nbB), 2),
            tA=float(tA),
        )

        hole, start = skeleton_hole(y, info, qS)
        if hole >= HOLE_MAX_S:
            why = (
                f"drop-out of {hole:.2f} s in the skeleton (it comes back in every seed), "
                f"{start:.1f} s after the zone start"
            )
            continue
        return (
            dict(
                qS=qS,
                n=n,
                info=info,
                skeleton_hole_s=round(hole, 2),
                _arrays=(y, instr, voice, Bi, Bv),
                _drums=drums,
            ),
            None,
        )
    return None, why


def save_skeleton(folder, sk, k):
    """Save the skeleton arrays as float16 sk<k>_{y,instr,voice,Bi,Bv,drums}.npy (the float16 rounding is part of the
    computation: guide and assembly read them back as they are)."""
    folder = Path(folder)
    arrays = sk.pop("_arrays")
    drums = sk.pop("_drums")
    sk["k"] = k

    for x, v in zip(("y", "instr", "voice", "Bi", "Bv"), arrays):
        np.save(folder / f"sk{k}_{x}.npy", v.astype(np.float16))
    np.save(folder / f"sk{k}_drums.npy", drums.astype(np.float16))
    return sk


def load_array(folder, k, name):
    return np.load(Path(folder) / f"sk{k}_{name}.npy").astype(np.float32)


def write_json(obj, path):
    json.dump(obj, open(path, "w"), indent=1, ensure_ascii=False, default=float)
