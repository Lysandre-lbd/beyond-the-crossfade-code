"""The four gates every generated transition must pass, and the duplicate rule.

  1. entry jump: the zone's first second against the second before, |jump| ≤ 1 dB;
  2. drop-out ("drop to zero" in the result files): never 0.15 s or more at −20 dB under A's median level, from 0.5 s
     before the zone to B's first beat + 0.25 s;
  3. exit jump: within 1.5 dB of what the real B does at the same place (not applied, and said so, when the arrival is
     less than 2 s into B);
  4. generated voice (Demucs): never 1 s or more with the separated voice within 15 dB of the mix.
Also written: the level jump at B's first beat. Duplicates: zone log-mel correlation ≥ 0.94.
"""

import itertools
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "10_choosing"), str(HERE.parent / "06_full_system")]
from audio import SR, level_db, level_db_native  # noqa
from skeleton import CONTEXT_S, gate_end, load_array  # noqa

ENTRY_JUMP_MAX_DB = 1.0
HOLE_DB, HOLE_MAX_S = -20.0, 0.15
EXIT_JUMP_MAX_DB = 1.5
VOICE_REL_DB, VOICE_MAX_S = -15.0, 1.0
DUPLICATE_CORR = 0.94  # zone correlation from which two renders count as one
_SEPARATOR = None


def generated_voice(out, t0, t1):
    """Demucs (htdemucs, CPU) on the zone; the separated voice at −15 dB or more under the mix (1 s windows,
    0.5 s hop) for 1 s or more. Returns (refused, peak dB, duration s)."""
    global _SEPARATOR
    import torch, demucs.api

    if _SEPARATOR is None:
        torch.set_num_threads(4)
        _SEPARATOR = demucs.api.Separator(model="htdemucs", device="cpu", shifts=1, overlap=0.25)
    z = torch.tensor(out[int(t0 * SR) : int(t1 * SR)].T.copy())
    _, st = _SEPARATOR.separate_tensor(z, SR)
    v = st["vocals"].mean(0).numpy()
    m = z.mean(0).numpy()
    r = np.array(
        [
            level_db(v[i : i + SR]) - level_db(m[i : i + SR])
            for i in range(0, max(1, len(m) - SR), SR // 2)
        ]
    )
    loud = r >= VOICE_REL_DB
    duration = max((len(list(g_)) for k_, g_ in itertools.groupby(loud) if k_), default=0) * 0.5
    return duration >= VOICE_MAX_S, round(float(r.max()) if len(r) else -99, 1), duration


def gates(folder, out, y, B, sk, task, with_voice=True):
    """The four gates. out = final clip, y = skeleton (both start 14 s before the zone)."""
    info = sk["info"]
    nA = int(CONTEXT_S * SR)
    Lz = int(task["zone_s"] * SR)
    m = int(info["m_s"] * SR)
    failed = []
    ref = float(
        np.median(
            [level_db_native(y.mean(1)[i : i + SR // 2]) for i in range(2 * SR, 13 * SR, SR // 4)]
        )
    )
    mm = out.mean(1)
    # 1. entry jump
    entry = round(float(level_db_native(mm[nA : nA + SR]) - level_db_native(mm[nA - SR : nA])), 1)
    if abs(entry) > ENTRY_JUMP_MAX_DB:
        failed.append(
            f"level jump of {entry:+.1f} dB at the entry of the zone (first second against the second before, threshold 1 dB)"
        )
    # 2. drop-out
    wn = int(0.1 * SR)
    hp = wn // 4
    run = best = 0
    end_hole = int((CONTEXT_S + gate_end(info, sk.get("qS"))) * SR)
    for i_ in range(int((CONTEXT_S - 0.5) * SR), min(len(mm) - wn, end_hole), hp):
        run = run + 1 if level_db_native(mm[i_ : i_ + wn]) - ref < HOLE_DB else 0
        best = max(best, run)
    hole = round(best * hp / SR, 2)
    if hole >= HOLE_MAX_S:
        failed.append(f"drop to zero of {hole:.2f} s (−20 dB under A)")
    # 3. exit jump, relative to the real B (instrumental only: B's real voice laid after the zone is removed first)
    Bv = load_array(folder, sk["k"], "Bv")
    v_after = np.zeros_like(out)
    end = nA + Lz
    L_ = max(0, min(len(out) - end, len(Bv) - m))
    v_after[end : end + L_] = Bv[m : m + L_]
    inst = (out - v_after).mean(1)
    exit_jump = float(level_db(inst[end : end + 2 * SR]) - level_db(inst[end - 2 * SR : end]))
    iB = sum(v_ for k_, v_ in B.stems.items() if k_ != "vocals").mean(1)
    T_ = float(info["arrival_s"])
    exit_rel = None
    real_b_jump = None
    if T_ >= 2.0:
        real_b_jump = float(
            level_db(iB[int(T_ * SR) : int((T_ + 2) * SR)])
            - level_db(iB[int((T_ - 2) * SR) : int(T_ * SR)])
        )
        exit_rel = exit_jump - real_b_jump
        if abs(exit_rel) > EXIT_JUMP_MAX_DB:
            failed.append(
                f"level jump of {exit_rel:+.1f} dB at the end of the zone (beyond what the real B does: {real_b_jump:+.1f} dB)"
            )
    # written, not a gate: jump at B's first beat
    tS = CONTEXT_S + gate_end(info, sk.get("qS")) - 0.25
    iS = int(tS * SR)
    b_first_beat = round(
        float(level_db_native(mm[iS : iS + SR]) - level_db_native(mm[iS - SR : iS])), 1
    )
    r = dict(
        hole_s=hole,
        entry_jump_db=entry,
        exit_jump_db=round(exit_jump, 1),
        exit_jump_rel_db=None if exit_rel is None else round(exit_rel, 2),
        real_b_exit_jump_db=None if real_b_jump is None else round(real_b_jump, 2),
        b_first_beat_jump_db=b_first_beat,
    )
    # 4. generated voice
    vg = None
    if with_voice:
        vg, vmax, vdur = generated_voice(out, CONTEXT_S + 0.5, CONTEXT_S + Lz / SR - 0.6)
        r.update(voice_zone_peak_db=vmax, voice_zone_s=vdur)
        if vg:
            failed.append(f"generated voice in the zone ({vdur:.1f} s at ≥ −15 dB, peak {vmax} dB)")
    r.update(
        failed=failed,
        passes=not failed,
        three_gates=dict(
            no_hole=hole < HOLE_MAX_S,
            entry_jump_1_db=abs(entry) <= ENTRY_JUMP_MAX_DB,
            no_invented_voice=(not vg) if with_voice else None,
        ),
    )
    return r


# ---- duplicates


def log_mel(y, t0, t1):
    """Log mel spectrogram (48 bands, 22.05 kHz, mono) between t0 and t1."""
    import librosa

    z = librosa.resample(y[int(t0 * SR) : int(t1 * SR)].mean(1), orig_sr=SR, target_sr=22050)
    return np.log(librosa.feature.melspectrogram(y=z, sr=22050, n_mels=48) + 1e-8)


def mel_corr(a, b):
    """Pearson correlation of two log-mel spectrograms over their common length, rounded to 0.001."""
    n = min(a.shape[1], b.shape[1])
    return round(float(np.corrcoef(a[:, :n].ravel(), b[:, :n].ravel())[0, 1]), 3)


def zone_mel(y, info):
    """The whole zone, from A's exit to the hand-over."""
    return log_mel(y, CONTEXT_S, CONTEXT_S + info["N"] / SR + float(info.get("m_s", 0)))
