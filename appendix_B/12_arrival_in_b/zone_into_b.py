"""Variant B at the arrival in B: the repainted zone is extended into B.

  B1   the zone is 2 bars of B longer; from B's first beat to the new end, the noise map goes down a straight line to 0
       (full system: 0.30 → 0.10 up to the end of the zone, then the real B takes over at once).
  B2   B1, and in the guide the second half of the zone (units 5 to 8, up to B's first beat) is replaced by B's instrumental
       taken from the arrival point, on the same level line as the guide.
  Assembly: the full system's, with B's real voice laid back over the extension. No bar of B is played twice.
  Gates: measured on the same render assembled without B's voice on the extension, with the hand-over moved to the end of the
       extension (the reason is in the README). The raw gates are kept beside.

    python zone_into_b.py prepare <songs dir> <control pair dir> <new pair dir> --arm B1|B2 --seeds 11,12,13 [--bars 2]
    python ../../06_full_system/run_pair.py generate <new pair dir> --sa3 <MLX port dir> [--model adapter.safetensors]
    python zone_into_b.py assemble <songs dir> <new pair dir> --arm pre|lora [--A <A> --B <B>]
    python arrival_measures.py compare <new pair dir> pre|lora <control pair dir> pre|lora <control seed>
The control pair folder is one written by 06_full_system/run_pair.py prepare; the seeds are its seeds.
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
from audio import SR, limiter  # noqa: E402
from skeleton import CONTEXT_S, load_array, write_json  # noqa: E402
from assemble import B_VOICE_FADE_S, level_on_line  # noqa: E402
from arrival_measures import b_first_beat_s  # noqa: E402
from pair_folder import clone_pair_folder, parse_seeds, read_pair_folder, write_tasks  # noqa: E402

EXTENSION_BARS = 2  # the zone goes on for 2 bars of B
QUOTE_FROM_UNIT = 4  # B2: the guide is replaced from the 5th of the 8 units of the zone
QUOTE_EDGE_S = 0.05  # B2: 50 ms crossfade at both ends of the replaced part
MAP_STEP_S = 0.05  # the noise map has one value every 0.05 s (06_full_system/guide.py)


# ---- the tasks (B1) and the guide (B2)


def extension_seconds(B, bars=EXTENSION_BARS):
    """`bars` bars of B at its tempo, rounded to 0.1 ms."""
    return round(bars * (4 * 60.0 / float(B.tempo)), 4)


def extend_task(task, sk, extension_s):
    """B1: a longer zone, and a noise map that goes down a straight line from its value at B's first beat to 0 at the new end
    (instead of 0.30 → 0.10 up to the old end, then the sudden stop)."""
    t = json.loads(json.dumps(task))
    zone0 = float(t["zone_s"])
    t["zone_s"] = round(zone0 + extension_s, 4)
    t["extension_s"] = extension_s
    t["zone_before_extension_s"] = zone0

    c = np.array(t["noise_map"], np.float32)
    tt = np.arange(len(c)) * MAP_STEP_S
    t_b = b_first_beat_s(sk)
    v0 = float(np.interp(t_b, tt, c))
    m = (tt >= t_b) & (tt <= CONTEXT_S + t["zone_s"])
    c[m] = np.interp(tt[m], [t_b, CONTEXT_S + t["zone_s"]], [v0, 0.0])
    t["noise_map"] = [round(float(x), 4) for x in c]
    t["sigma"] = float(max(t["noise_map"]))
    return t


def _mean_level_db(x):
    """Level of a float32 passage, computed here for this one match (not the level functions of audio.py)."""
    return 20 * np.log10(np.sqrt(np.mean(x**2)) + 1e-9)


def quote_b_in_guide(folder, B, sk, task):
    """B2: write a guide where the second half of the engine zone is B's own instrumental from its arrival point, multiplied by the
    guide's gain line and scale, brought to the mean level of the part it replaces, with 50 ms crossfades. Returns the new file.
    """
    folder = Path(folder)
    k = sk["k"]
    info = sk["info"]
    Z = [float(z) for z in info["Z_s"]]
    N = int(info["N"])

    guide, _ = sf.read(task["guide"], dtype="float32", always_2d=True)
    gain = np.load(folder / f"sk{k}_guide_gain.npy").astype(np.float32)
    scale = float(task["scale"])

    i_m = int(round(Z[QUOTE_FROM_UNIT] * SR))
    n = N - i_m
    t_arrival = float(info["arrival_s"])

    # B's instrumental from the arrival point, on the guide's line, at the level of what it replaces
    b_instr = (B.stems["drums"] + B.stems["bass"] + B.stems["other"])[
        int(t_arrival * SR) : int(t_arrival * SR) + n
    ].astype(np.float32)
    nA = int(CONTEXT_S * SR)
    replaced = guide[nA + i_m : nA + N]
    quote = b_instr * gain[i_m:N, None] * scale
    quote *= 10 ** ((_mean_level_db(replaced) - _mean_level_db(quote)) / 20)

    # crossfade at both ends of the replaced part
    f = int(QUOTE_EDGE_S * SR)
    w = np.ones(n, np.float32)
    w[:f] = np.linspace(0, 1, f)
    w[-f:] = np.linspace(1, 0, f)

    guide[nA + i_m : nA + N] = replaced * (1 - w[:, None]) + quote * w[:, None]
    out = folder / f"sk{k}_guide_B2.wav"
    sf.write(out, np.clip(guide, -1, 1), SR, subtype="FLOAT")
    return out


def prepare(a):
    from song import load_song

    seeds = parse_seeds(a.seeds)
    tasks, meta, k = clone_pair_folder(a.witness_dir, a.new_dir, seeds, f"_{a.arm}")
    W = Path(a.new_dir)
    # the tasks of the new folder are written at the end
    sk = json.load(open(W / "skeletons.json"))[k]

    B = load_song(Path(a.songs) / tasks[0]["pair"].split("-", 1)[1])
    ext = extension_seconds(B, a.bars)
    # one guide per skeleton: the seeds of a skeleton share it
    guide_b2 = quote_b_in_guide(W, B, sk, tasks[0]) if a.arm == "B2" else None

    new_tasks = []
    for t in tasks:
        nt = extend_task(t, sk, ext)
        if guide_b2 is not None:
            nt["guide"] = str(guide_b2.resolve())
        new_tasks.append(nt)

    write_tasks(W, new_tasks, meta)
    write_json(
        dict(
            variant=f"zone extended into B, arm {a.arm}",
            witness=Path(a.witness_dir).name,
            seeds=seeds,
            extension_s=ext,
            bar_of_b_s=round(ext / a.bars, 4),
            b_first_beat_in_render_s=round(b_first_beat_s(sk), 3),
            zone_before_extension_s=float(tasks[0]["zone_s"]),
        ),
        W / "variant.json",
    )
    print(
        f"{a.arm}: zone {tasks[0]['zone_s']:.2f} s + {ext} s into B, "
        f"seeds {seeds} → {W / 'tasks.json'}"
    )
    return 0


# ---- the assembly with the extension


def assemble_extended(folder, A, sk, task, g, b_voice_on_extension=True):
    """06_full_system/assemble.py:assemble_one for a zone that ends after the hand-over of the skeleton. g = the raw render.
    Returns (final sound, skeleton y, voices under the zone v). Differences from the full system, both on the extension only:
    the voices removed under the zone go up to the end of the extension, and B's real voice is laid back over it, faded like the zone.
    """
    info = sk["info"]
    k = sk["k"]
    y = load_array(folder, k, "y")
    voice = load_array(folder, k, "voice")
    Bv = load_array(folder, k, "Bv")

    N = int(info["N"])
    m0 = int(info["m_s"] * SR)
    nA = int(CONTEXT_S * SR)
    Lz = int(task["zone_s"] * SR)
    m = Lz - N

    # the voices removed under the zone, up to the end of the extension
    v = np.zeros_like(y)
    v[nA : nA + N] = voice[:N]
    v[nA + N : nA + N + m] = Bv[:m]

    # the repaint at the level of the line, crossfaded with the skeleton without voices
    # over 0.4 s at both ends (as in the full system)
    g = g / task["scale"]
    gz = level_on_line(g[nA : nA + Lz], y - v, sk)

    out = y.copy()
    f = int(info.get("final_fade_s", 0.4) * SR)
    w = np.ones(Lz, np.float32)
    w[:f] = np.linspace(0, 1, f)
    w[-f:] = np.linspace(1, 0, f)

    seg = slice(nA, nA + Lz)
    sk_ = (y[seg] - v[seg]).copy()
    sk_[:f] = level_on_line(sk_, y - v, sk)[:f]

    out[seg] = sk_ * (1 - w[:, None]) + gz[:Lz] * w[:, None]

    # B's real voice over the extension (from the hand-over of the skeleton to the end of the zone)
    if b_voice_on_extension:
        out[nA + N + m0 : nA + Lz] += Bv[m0:m] * w[N + m0 : Lz, None]

    # after the zone, B's real voice comes in over 50 ms; A's real voice keeps a tail of
    # at most one bar (as in the full system)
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


def corrected_gates(folder, A, B, sk, task, g):
    """The gates measured without B's real voice on the extension, hand-over at the end of the extension:
    gates 1 to 3 instrument against instrument, as in the full system; gate 4 on a zone where any voice left is an invented one.
    """
    from gates import gates, generated_voice

    out0, y, _ = assemble_extended(folder, A, sk, task, g, b_voice_on_extension=False)
    moved = json.loads(json.dumps(sk))
    moved["info"]["m_s"] = (int(task["zone_s"] * SR) - int(sk["info"]["N"])) / SR
    r = gates(folder, out0, y, B, moved, task, with_voice=False)
    refused, peak, duration = generated_voice(
        out0, CONTEXT_S + 0.5, CONTEXT_S + task["zone_s"] - 0.6
    )
    failed = list(r["failed"]) + (
        [f"generated voice in the zone ({duration:.1f} s at ≥ −15 dB, peak {peak} dB)"]
        if refused
        else []
    )
    return dict(
        failed=failed,
        passes=not failed,
        voice_zone_peak_db=peak,
        voice_zone_s=duration,
        exit_jump_rel_db=r.get("exit_jump_rel_db"),
        hole_s=r["hole_s"],
        entry_jump_db=r["entry_jump_db"],
    )


def assemble(a):
    from gates import gates
    from song import load_song

    W = Path(a.pair_dir)
    arm = a.arm
    sks, tasks, meta = read_pair_folder(W)
    pa, pb = (a.A, a.B) if a.A else tasks[0]["pair"].split("-", 1)
    A, B = load_song(Path(a.songs) / pa), load_song(Path(a.songs) / pb)
    raw, fin = W / f"raw_{arm}", W / f"final_{arm}"
    fin.mkdir(exist_ok=True)
    res = []

    for t in tasks:
        sk = sks[meta[t["id"]]["k"]]
        info = sk["info"]
        fr = raw / f"{t['id']}.flac"
        r = dict(
            id=t["id"],
            arm=arm,
            k=sk["k"],
            seed=t["seed"],
            exit_a_s=round(float(info["tA"]), 2),
            arrival_b_s=float(info["arrival_s"]),
            zone_s=[CONTEXT_S, round(CONTEXT_S + t["zone_s"], 2)],
            end_of_extension_s=round(
                CONTEXT_S + t["zone_before_extension_s"] + t["extension_s"], 3
            ),
        )
        if not fr.exists():
            res.append(dict(r, failed=["no render"], passes=False))
            continue

        g, sr = sf.read(fr, dtype="float32", always_2d=True)
        if sr != SR or len(g) < int(CONTEXT_S * SR) + int(t["zone_s"] * SR):
            res.append(
                dict(r, failed=[f"unexpected render ({sr} Hz, {len(g)} samples)"], passes=False)
            )
            continue

        out, y, _ = assemble_extended(W, A, sk, t, g)
        ff = fin / f"{t['id']}.flac"
        sf.write(ff, out, SR, subtype="PCM_16")

        # the full system's gates as they are: kept beside, not the verdict
        raw_gates = gates(W, out, y, B, sk, t, with_voice=True)
        fixed = corrected_gates(W, A, B, sk, t, g)
        r.update(
            passes=fixed["passes"],
            failed=fixed["failed"],
            gates=fixed,
            raw_gates=raw_gates,
            b_first_beat_jump_db=raw_gates["b_first_beat_jump_db"],
            file=ff.name,
        )
        res.append(r)
        print(
            f"{arm} {t['id']}: "
            + ("passes" if r["passes"] else "refused: " + " ; ".join(r["failed"])),
            flush=True,
        )

    write_json(
        dict(
            arm=arm,
            model=a.model_name,
            gates=(
                "the full system's four gates, measured without B's real voice on the extension, "
                "hand-over at the end of the extension"
            ),
            renders=res,
            n_pass=sum(bool(r.get("passes")) for r in res),
        ),
        W / f"results_{arm}.json",
    )
    print(f"assembly {arm}: {sum(bool(r.get('passes')) for r in res)} of {len(res)} renders pass")
    return 0


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare")
    p.add_argument("songs")
    p.add_argument("witness_dir")
    p.add_argument("new_dir")
    p.add_argument("--arm", choices=["B1", "B2"], required=True)
    p.add_argument("--seeds", required=True)
    p.add_argument("--bars", type=int, default=EXTENSION_BARS)

    s = sub.add_parser("assemble")
    s.add_argument("songs")
    s.add_argument("pair_dir")
    s.add_argument("--arm", choices=["pre", "lora"], required=True)
    s.add_argument("--A")
    s.add_argument("--B")
    s.add_argument("--model-name", default=None)

    a = ap.parse_args()
    return {"prepare": prepare, "assemble": assemble}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
