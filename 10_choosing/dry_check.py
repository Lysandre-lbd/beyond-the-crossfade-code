"""Check one (exit, arrival) BEFORE generating: can the skeleton be built, and does the un-generated guide already fail a gate?

Verdict:
  feasible     the skeleton can be built (06_full_system/skeleton.py);
  clean guide  the gates of 11_selection, run on the guide itself, all pass (the generated-voice gate needs a real render
               and is not run), and none of the skeleton checks below fails.
"""

import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "06_full_system"), str(HERE.parent / "11_selection")]
from audio import SR, as_stored_flac16  # noqa
from places import describe_b_start, voice_resume_after, zone_options  # noqa
from skeleton import (
    CONTEXT_S,
    HOLE_MAX_S,
    B_FOUND_MIN_CORR,
    N2,
    beat_time,
    build_skeleton,
    save_skeleton,
)  # noqa
from guide import noise_map, write_guides  # noqa
from assemble import assemble_one  # noqa
from gates import gates  # noqa

REGULAR_BAR_TOLERANCE = 0.10  # borrowed drum bars within 10 % of A's local bar
NOISE_STEP_S = 0.05  # the noise map has one value every 0.05 s


def skeleton_checks(A, B, sk, seconds, zone_s):
    """The checks that can fail on a built skeleton. Each is (name, ok, detail)."""
    I = sk["info"]
    out = []
    out.append(
        (
            "tempo ramp within 20 %",
            abs(I["ramp_pct"]) <= 20.0,
            f"{I['ramp_pct']:+.1f} % over {I['ramp_units']} units",
        )
    )
    dA = I["a_drums"]
    P = np.asarray(A.downbeats, float)
    src = dA["source_bars"]
    dd = np.array([P[b + 1] - P[b] for b in src])
    loc = A.local_bar(float(I["tA"]) - 8)
    out.append(
        (
            "A's borrowed drum bars are regular",
            bool((np.abs(dd / loc - 1) <= REGULAR_BAR_TOLERANCE).all()),
            f"source bars {src[0]}–{src[-1]}: {dd.min():.3f}–{dd.max():.3f} s for a local bar of {loc:.3f} s; {dA['offset_from_exit_bars']} bar(s) from the exit",
        )
    )
    out.append(
        (
            "no drop-out in the skeleton (≥ 0.5 s at −20 dB under A)",
            sk["skeleton_hole_s"] < HOLE_MAX_S,
            f"longest low passage {sk['skeleton_hole_s']} s",
        )
    )
    out.append(
        (
            "the interlude ends at the arrival in B",
            abs(I["b_found_s"] + I["m_s"] - I["arrival_s"]) <= 0.06
            and I["b_found_corr"] >= B_FOUND_MIN_CORR,
            f"B at the zone end {I['b_found_s']:.3f} s (corr {I['b_found_corr']}) + {I['m_s']:.3f} s repainted; arrival {I['arrival_s']:.2f} s",
        )
    )
    T0 = float(B.downbeats[0])
    out.append(
        (
            "nothing of B's start is skipped",
            I["b_found_s"] - (I["N"] / SR - beat_time(I["Z_s"], sk["qS"])) <= T0 + 0.06,
            f"B enters on its first beat ({T0:.2f} s) at quarter {sk['qS']} of the zone",
        )
    )
    c = np.array(noise_map(dict(seconds=seconds, zone_s=zone_s), sk, N2["noise_map"]))
    tt = np.arange(len(c)) * NOISE_STEP_S
    z0, z1 = CONTEXT_S, CONTEXT_S + zone_s
    t_loop = CONTEXT_S + beat_time(I["Z_s"], I["q_loop"])
    beat = (I["Z_s"][1] - I["Z_s"][0]) / max(1.0, float(I["k"])) / 4
    ok = (
        len(c) == len(np.arange(0, seconds + 0.05, 0.05))
        and abs(c.min() - 0.10) < 1e-6
        and abs(c.max() - 0.80) < 1e-6
        and bool((c[tt < z0 - 1e-6] == 0.10).all())
        and bool((c[tt > z1 + 1e-6] == 0.10).all())
        and bool((c[(tt >= z0 + beat + 0.05) & (tt < t_loop - 0.05)] == 0.80).all())
        and bool((np.diff(c[(tt >= t_loop) & (tt <= z1)]) <= 1e-9).all())
    )
    out.append(
        ("noise map (shape N)", ok, f"{len(c)} values; 0.80 until B's looped bar at {t_loop:.2f} s")
    )
    return out


def dry_check(A, B, tA, T, settings=N2, keep_folder=None):
    """Build the skeleton for exit tA (s in A) and arrival T (s in B), write its guide in a scratch folder, assemble the guide itself as if it were
    a render, and run the gates (without the generated-voice gate). Returns a JSON-ready verdict. keep_folder: keep the skeleton files there.
    """
    b_start = describe_b_start(B)
    zones = zone_options(b_start, T, settings["units"])
    if not zones:
        return dict(
            feasible=False,
            reason=f"arrival at {T:.2f} s out of reach of the zone (between B's first beat, {b_start['first_beat_s']} s, and 2.2 units after)",
        )
    # A crash while building the skeleton or its guide (for example Rubber Band refusing a stretch) makes the exit infeasible,
    # with the end of the error as the reason.
    try:
        sk, why = build_skeleton(A, B, float(tA), float(T), zones, settings)
    except Exception as e:
        return dict(feasible=False, reason=f"{type(e).__name__}: {e}"[-400:])
    if sk is None:
        return dict(feasible=False, reason=why)
    folder = Path(keep_folder) if keep_folder else Path(tempfile.mkdtemp(prefix="dry_check_"))
    folder.mkdir(parents=True, exist_ok=True)
    try:
        try:
            # float16 files, read back by the guide and the assembly
            sk = save_skeleton(folder, sk, 0)
            sk["voice_resume_s"] = round(voice_resume_after(A, float(tA)), 2)
            _, guide_file, scale, seconds, zone_s = write_guides(folder, A, sk)
            task = dict(zone_s=zone_s, scale=scale, seconds=seconds)
            checks = skeleton_checks(A, B, sk, seconds, zone_s)
        except Exception as e:
            return dict(feasible=False, reason=f"{type(e).__name__}: {e}"[-400:])
        # If the dry assembly crashes, the exit stays feasible but its guide is not clean.
        try:
            guide = sf.read(guide_file, dtype="float32", always_2d=True)[0]
            render = as_stored_flac16(guide)  # the guide as a 16-bit FLAC, like a render
            out, y, _ = assemble_one(folder, A, sk, task, render)
            g = gates(folder, out, y, B, sk, task, with_voice=False)
        except Exception as e:
            g = dict(
                failed=[f"dry assembly failed: {type(e).__name__}: {e}"[:300]],
                hole_s=None,
                entry_jump_db=None,
                exit_jump_rel_db=None,
                b_first_beat_jump_db=None,
            )
    finally:
        if not keep_folder:
            shutil.rmtree(folder, ignore_errors=True)
    failed_checks = [f"{n}: {d}" for n, ok, d in checks if not ok]
    I = sk["info"]
    return dict(
        feasible=True,
        clean_guide=(not g["failed"] and not failed_checks),
        gates_on_guide=g["failed"],
        zero_passage_on_guide_s=g["hole_s"],
        entry_jump_on_guide_db=g["entry_jump_db"],
        exit_jump_rel_on_guide_db=g["exit_jump_rel_db"],
        b_first_beat_jump_on_guide_db=g["b_first_beat_jump_db"],
        failed_skeleton_checks=failed_checks,
        ramp_pct=I["ramp_pct"],
        ramp_units=I["ramp_units"],
        qS=sk["qS"],
        zone_s=round(zone_s, 3),
        repainted_b_s=I["m_s"],
        skeleton_hole_s=sk["skeleton_hole_s"],
        a_drums=I["a_drums"],
    )
