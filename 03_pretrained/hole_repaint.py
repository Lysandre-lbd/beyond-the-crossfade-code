"""Design 1 (and the render of design 3): the generator fills the gap between A and B on its own.
The guide is 16 s of real A, silence over the whole zone, 16 s of real B; the zone is generated entirely.
Without --model this is INP (key G); with it, PM (keys P and F2; arm "lora", though the adapter is DoRA).

    python hole_repaint.py prepare  <songs dir> <A> <B> <work dir> --exit S --arrival S --zone L --seeds 2074301,2074302,...
    python hole_repaint.py generate <work dir> --sa3 <MLX port dir> [--sa3-python PY] [--model adapter.safetensors]
    python hole_repaint.py assemble <songs dir> <A> <B> <work dir> --arm pre|lora
"""

import argparse, json, os, subprocess, sys
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "10_choosing"), str(ROOT / "06_full_system"), str(ROOT / "11_selection")]
from audio import SR, db_to_gain, level_db  # noqa: E402
from song import load_song  # noqa: E402

# ---- the guide and the generation
BEFORE_S = 16.0  # real A before the zone
AFTER_S = 16.0  # real B after the zone
SPLICE = int(0.005 * SR)  # 5 ms linear joins, inside the zone
NOISE = 1.0  # the zone is generated entirely
OVERLAP_S = 1.0
SCHEME = "R50"  # same branch weights as the full system
GUIDE_HEADROOM = 0.95

# ---- the assembly and the gates
SPLICE_MAX_DB = 3.0  # level step at a splice beyond the song's own step at the same instant
# zone gain only if the zone is further than this from the mean level of A and B
LEVEL_TOLERANCE_DB = 1.5
ZONE_GAIN_MAX_DB = 6.0
LEVEL_WINDOW_S = 8.0
HOLE_DB, HOLE_MAX_S = -20.0, 0.15


def excerpt(song, t0, t1):
    """Full mix between t0 and t1; before 0 s a song is silence (for an arrival at B's very start)."""
    x = song.mix()
    pad = 0

    if t0 < 0:
        pad = int(round(-t0 * SR))
        t0 = 0.0

    a, b = int(round(t0 * SR)), int(round(t1 * SR))
    assert 0 <= a < b <= len(x), (song.id, t0, t1, len(x) / SR)
    y = x[a:b].copy()
    return np.concatenate([np.zeros((pad, y.shape[1]), y.dtype), y]) if pad else y


def pieces(A, B, tA, tB, L):
    """Real A before the exit, real B after the arrival, the 5 ms of each for the joins, each song's own level step."""
    nZ = int(round(L * SR))
    q = SR // 4
    A0 = excerpt(A, tA - BEFORE_S, tA)
    A1 = excerpt(A, tA, tA + 0.25)
    Aq = excerpt(A, tA - 0.25, tA)
    sA = level_db(A1.mean(1)[:q]) - level_db(Aq.mean(1)[-q:])
    level_A = level_db(A0[-int(LEVEL_WINDOW_S * SR) :].mean(1))
    B0 = excerpt(B, tB - 0.25, tB)
    B1 = excerpt(B, tB, tB + AFTER_S)
    sB = level_db(B1.mean(1)[:q]) - level_db(B0.mean(1)[-q:])
    level_B = level_db(B1[: int(LEVEL_WINDOW_S * SR)].mean(1))
    return dict(
        A0=A0,
        A_next=A1[:SPLICE],
        B_lead=B0[-SPLICE:],
        B1=B1,
        nZ=nZ,
        natural_step_a_db=round(sA, 2),
        natural_step_b_db=round(sB, 2),
        level_a_db=round(level_A, 2),
        level_b_db=round(level_B, 2),
    )


def background(m):
    return np.concatenate([m["A0"], np.zeros((m["nZ"], 2), np.float32), m["B1"]])


def prepare(a):
    from guide import prompt_text

    A, B = load_song(Path(a.songs) / a.A), load_song(Path(a.songs) / a.B)
    W = Path(a.work)
    (W / "guides").mkdir(parents=True, exist_ok=True)

    m = pieces(A, B, a.exit, a.arrival, a.zone)
    n0 = len(m["A0"])
    nF = n0 + m["nZ"]
    pair = f"{a.A}-{a.B}"

    base = background(m)
    G = min(1.0, GUIDE_HEADROOM / float(np.abs(base).max()))
    guide = np.clip(base * G, -1, 1)

    # the canvas is the guide: the zone is already at zero
    fg, fc = W / "guides" / f"{pair}_guide.wav", W / "guides" / f"{pair}_canvas.wav"
    sf.write(fg, guide, SR, subtype="FLOAT")
    sf.write(fc, guide, SR, subtype="FLOAT")

    seconds = len(guide) / SR
    L = m["nZ"] / SR
    t = np.arange(0, seconds + 0.05, 0.05)
    nmap = np.where((t >= BEFORE_S) & (t <= BEFORE_S + L), NOISE, 0.0)

    ta, tb = prompt_text(A), prompt_text(B)
    prompts = {"A": ta, "J": tb, "B": tb}
    seeds = [int(s) for s in a.seeds.split(",")]

    tasks = [
        dict(
            id=f"hole_{pair}_s{g}",
            pair=pair,
            seed=g,
            seconds=seconds,
            overlap_s=OVERLAP_S,
            context_a_s=BEFORE_S,
            zone_s=L,
            canvas=str(fc.resolve()),
            guide=str(fg.resolve()),
            sigma=NOISE,
            scheme=SCHEME,
            scale=G,
            prompts=prompts,
            noise_map=[round(float(x), 4) for x in nmap],
        )
        for g in seeds
    ]
    json.dump(tasks, open(W / "tasks.json", "w"))
    d = dict(
        pair=pair,
        a=a.A,
        b=a.B,
        n0=n0,
        nF=nF,
        zone_start_s=BEFORE_S,
        zone_end_s=round(nF / SR, 6),
        zone_s=round(L, 6),
        seconds=round(seconds, 6),
        guide_scale=G,
        exit_a_s=a.exit,
        arrival_b_s=a.arrival,
        prompts=prompts,
        seeds=seeds,
        **{k: m[k] for k in ("natural_step_a_db", "natural_step_b_db", "level_a_db", "level_b_db")},
    )
    json.dump(d, open(W / "place.json", "w"), indent=1)
    print(
        f"{len(tasks)} task(s) → {W / 'tasks.json'}; "
        f"zone {BEFORE_S}–{nF / SR:.3f} s, file {seconds:.2f} s"
    )
    return 0


def generate(a):
    W = Path(a.work).resolve()
    arm = "lora" if a.model else "pre"
    py = a.sa3_python or str(Path(a.sa3) / ".venv/bin/python")

    cmd = [
        py,
        str(ROOT / "06_full_system/generate.py"),
        str(W / "tasks.json"),
        str(W / f"raw_{arm}"),
        "--sa3",
        str(Path(a.sa3).resolve()),
        "--main-python",
        sys.executable,
    ]
    if a.model:
        cmd += ["--model", str(Path(a.model).resolve()), "1.0"]
    with open(W / f"generate_{arm}.log", "a") as log:
        return subprocess.run(
            cmd,
            env=dict(os.environ, HF_HUB_OFFLINE="1"),
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
        ).returncode


def splice(base, gen, d, m):
    """The generated zone (÷ guide scale, one constant gain if its level is off) between the untouched real A and B."""
    n0, nF = d["n0"], d["nF"]
    gz = gen[n0:nF] / d["guide_scale"]
    target = (d["level_a_db"] + d["level_b_db"]) / 2
    lev = level_db(gz.mean(1))
    gap = target - lev

    cg = (
        float(np.clip(gap, -ZONE_GAIN_MAX_DB, ZONE_GAIN_MAX_DB))
        if abs(gap) > LEVEL_TOLERANCE_DB
        else 0.0
    )
    gz = gz * db_to_gain(cg)

    w = np.linspace(0, 1, SPLICE, dtype=np.float32)[:, None]
    out = base.copy()
    out[n0:nF] = gz

    out[n0 : n0 + SPLICE] = m["A_next"] * (1 - w) + gz[:SPLICE] * w
    out[nF - SPLICE : nF] = gz[-SPLICE:] * (1 - w) + m["B_lead"] * w
    assert np.array_equal(out[:n0], base[:n0]) and np.array_equal(out[nF:], base[nF:])
    return out, dict(
        zone_level_db=round(lev, 2),
        target_db=round(target, 2),
        gap_db=round(gap, 2),
        zone_gain_db=round(cg, 2),
    )


def gates(out, d):
    """Three gates: a drop-out, a level step at a splice beyond the song's own, a generated voice (see gates.py)."""
    from gates import VOICE_REL_DB, generated_voice

    n0, nF = d["n0"], d["nF"]
    mm = out.mean(1)
    failed = []
    r = {}

    # gate 1: longest drop-out from 0.5 s before the exit to 0.25 s after the arrival, against A's level
    ref = float(
        np.median(
            [
                level_db(mm[i : i + SR // 2])
                for i in range(int((BEFORE_S - 12) * SR), int((BEFORE_S - 1) * SR), SR // 4)
            ]
        )
    )
    wn = int(0.1 * SR)
    hp = wn // 4
    run = best = 0
    where = None

    for i_ in range(int((BEFORE_S - 0.5) * SR), min(len(mm) - wn, nF + int(0.25 * SR)), hp):
        run = run + 1 if level_db(mm[i_ : i_ + wn]) - ref < HOLE_DB else 0
        if run > best:
            best = run
            where = (i_ + wn) / SR - BEFORE_S

    r["hole_s"] = round(best * hp / SR, 2)
    if r["hole_s"] >= HOLE_MAX_S:
        failed.append(
            f"drop to zero of {r['hole_s']:.2f} s (−20 dB under A), "
            f"ending {where:.2f} s after the exit"
        )

    # gate 2: level step at each splice
    q = SR // 4
    sp = {}
    for name, i, s0 in (
        ("exit_of_a", n0, d["natural_step_a_db"]),
        ("arrival_in_b", nF, d["natural_step_b_db"]),
    ):
        s_ = level_db(mm[i : i + q]) - level_db(mm[i - q : i])
        sp[name] = dict(step_db=round(s_, 2), natural_step_db=s0, gap_db=round(s_ - s0, 2))
        if abs(s_ - s0) > SPLICE_MAX_DB:
            failed.append(
                f"splice {name}: step {s_:+.1f} dB against {s0:+.1f} dB in the song "
                f"(gap > {SPLICE_MAX_DB} dB)"
            )
    r["splices"] = sp

    # gate 3: generated voice in the zone
    vg, vmax, vdur = generated_voice(out, BEFORE_S + 0.5, nF / SR - 0.6)
    r["voice_zone"] = dict(voice=bool(vg), peak_db=vmax, duration_s=vdur)
    if vg:
        failed.append(
            f"generated voice in the zone ({vdur:.1f} s at ≥ {VOICE_REL_DB:.0f} dB under the mix, "
            f"peak {vmax} dB)"
        )
    return failed, r


def assemble(a):
    A, B = load_song(Path(a.songs) / a.A), load_song(Path(a.songs) / a.B)
    W = Path(a.work)
    d = json.load(open(W / "place.json"))

    m = pieces(A, B, d["exit_a_s"], d["arrival_b_s"], d["zone_s"])
    base = background(m)
    raw, fin = W / f"raw_{a.arm}", W / f"final_{a.arm}"
    fin.mkdir(exist_ok=True)
    res = []

    for g in d["seeds"]:
        fr = raw / f"hole_{d['pair']}_s{g}.flac"
        e = dict(seed=g)

        if not fr.exists():
            res.append(dict(e, passes=False, failed=["no render"]))
            continue

        gen = sf.read(fr, dtype="float32", always_2d=True)[0]

        if len(gen) < d["nF"]:
            res.append(dict(e, passes=False, failed=[f"render too short ({len(gen) / SR:.2f} s)"]))
            continue

        y, lev = splice(base, gen, d, m)
        failed, r = gates(y, d)
        pk = float(np.abs(y).max())
        # peak > 1: whole file × 0.99 / peak, no clipping
        sc = 0.99 / pk if pk > 1.0 else 1.0

        f = fin / f"s{g}.wav"
        sf.write(f, y * sc, SR, subtype="PCM_24")
        e.update(
            file=f.name,
            passes=not failed,
            failed=failed,
            peak_before=round(pk, 4),
            file_gain=round(sc, 5),
            **lev,
            **r,
        )
        res.append(e)
        print(
            f"{a.arm} seed {g}: {'passes' if not failed else 'REFUSED ' + ' ; '.join(failed)}; "
            f"zone gain {lev['zone_gain_db']:+.2f} dB; peak {pk:.3f}",
            flush=True,
        )
    ok = [e for e in res if e["passes"]]
    kept = ok[0] if ok else next((e for e in res if "file" in e), None)
    out = dict(
        pair=d["pair"],
        arm=a.arm,
        kept_seed=kept and kept["seed"],
        passes=bool(ok),
        rule=(
            "first seed that passes the gates"
            if ok
            else "NO SEED PASSES: first seed kept (written; a failing system is not hidden)"
        ),
        n_pass=len(ok),
        n_refused=len(res) - len(ok),
        zone_start_s=d["zone_start_s"],
        zone_end_s=d["zone_end_s"],
        renders=res,
    )
    json.dump(
        out, open(W / f"results_{a.arm}.json", "w"), indent=1, ensure_ascii=False, default=float
    )
    print(f"{out['n_pass']}/{len(res)} pass; kept seed {out['kept_seed']} ({out['rule']})")
    return 0


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare")
    p.add_argument("songs")
    p.add_argument("A")
    p.add_argument("B")
    p.add_argument("work")

    p.add_argument("--exit", type=float, required=True)
    p.add_argument("--arrival", type=float, required=True)
    p.add_argument("--zone", type=float, required=True)
    p.add_argument("--seeds", required=True)

    g = sub.add_parser("generate")
    g.add_argument("work")
    g.add_argument("--sa3", required=True)
    g.add_argument("--sa3-python")
    g.add_argument("--model")

    s = sub.add_parser("assemble")
    s.add_argument("songs")
    s.add_argument("A")
    s.add_argument("B")
    s.add_argument("work")
    s.add_argument("--arm", choices=["pre", "lora"], required=True)

    a = ap.parse_args()
    return {"prepare": prepare, "generate": generate, "assemble": assemble}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
