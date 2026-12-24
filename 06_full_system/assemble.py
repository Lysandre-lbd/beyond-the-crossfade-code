"""After generation: put the repaint at the right level, lay back the real voices, and build the final clip
(14 s of A, the interlude, then B).
"""

import numpy as np

from audio import SR, level_db, limiter
from skeleton import CONTEXT_S, gate_end, load_array

LINE_CLIP_DB = 12.0  # the level correction stays within ±12 dB
B_VOICE_FADE_S = 0.05  # B's real voice comes in at the end of the zone


def level_on_line(gz, yv, sk):
    """Put the generated zone gz on the level line (defined in guide.py, guide_gain_line); after B's first beat it follows the
    skeleton without voices yv. 0.5 s windows on the first bar, 2 s after."""
    info = sk["info"]
    nA = int(CONTEXT_S * SR)
    tS = gate_end(info, sk.get("qS")) - 0.25
    iS = nA + int(tS * SR)
    LA = level_db(yv[nA - SR : nA])
    LB = level_db(yv[iS : iS + 2 * SR])
    d, centres = [], []
    bar = (info["Z_s"][1] - info["Z_s"][0]) / max(1.0, float(info.get("k", 2)))
    windows = [(i, SR // 2) for i in range(0, int(bar * SR), SR // 8)] + [
        (i, 2 * SR) for i in range(int(bar * SR), max(int(bar * SR) + 1, len(gz) - 2 * SR), SR // 2)
    ]
    for i, w in windows:
        t = (i + w / 2) / SR
        target = (
            LA + (LB - LA) * min(1.0, t / max(tS, 1e-3))
            if t < tS
            else level_db(yv[nA + i : nA + i + w])
        )
        d.append(float(np.clip(target - level_db(gz[i : i + w]), -LINE_CLIP_DB, LINE_CLIP_DB)))
        centres.append(i + w // 2)
    return gz * (10 ** (np.interp(np.arange(len(gz)), centres, d) / 20)).astype(np.float32)[:, None]


def assemble_one(folder, A, sk, task, g):
    """g = raw render of generate.py (stereo, 44.1 kHz). Returns (final sound, skeleton y, voices of the zone v).
    Laid back: A's real voice (a tail of at most one bar, squared fade) and B's (from the hand-over, over 50 ms);
    the repaint is crossfaded with the skeleton over 0.4 s at both ends."""
    info = sk["info"]
    k = sk["k"]
    y = load_array(folder, k, "y")
    voice = load_array(folder, k, "voice")
    Bv = load_array(folder, k, "Bv")
    N = int(info["N"])
    m = int(info["m_s"] * SR)
    nA = int(CONTEXT_S * SR)
    Lz = int(task["zone_s"] * SR)
    v = np.zeros_like(y)
    v[nA : nA + N] = voice[:N]
    v[nA + N : nA + N + m] = Bv[:m]
    g = g / task["scale"]
    gz = level_on_line(g[nA : nA + Lz], y - v, sk)
    out = y.copy()
    f = int(info.get("final_fade_s", 0.4) * SR)
    w = np.ones(Lz, np.float32)
    w[:f] = np.linspace(0, 1, f)
    w[-f:] = np.linspace(1, 0, f)
    seg = slice(nA, nA + Lz)
    sk_ = (y[seg] - v[seg]).copy()
    # the straight line on the skeleton too during the entry crossfade
    sk_[:f] = level_on_line(sk_, y - v, sk)[:f]
    out[seg] = sk_ * (1 - w[:, None]) + gz[:Lz] * w[:, None]
    f2 = int(B_VOICE_FADE_S * SR)
    vp = Bv[m : m + f2]
    out[nA + Lz : nA + Lz + len(vp)] -= vp * (1 - np.linspace(0, 1, len(vp)))[:, None]
    tA_ = float(info["tA"])
    bar_ = float(A.local_bar(tA_ - 2))
    resume_ = float(sk["voice_resume_s"])
    nb_ = max(0, int(min(bar_, resume_ - tA_ - 0.05) * SR))
    tail_ = A.stems["vocals"][int(tA_ * SR) : int(tA_ * SR) + nb_].astype(np.float32)
    env_ = np.linspace(1, 0, len(tail_)) ** 2
    out[nA : nA + len(tail_)] += tail_ * env_[:, None]
    return limiter(out)[0], y, v
