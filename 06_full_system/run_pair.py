"""Run the full system on one pair of songs: prepare (skeleton, guide, tasks), generate (Stable Audio, GPU),
assemble (voices, gates, duplicates).

    python run_pair.py prepare  <songs dir> <A> <B> <pair dir> [--choice choice.json | --exit S --arrival S] [--seeds 6 | --seeds 11,12,13] [--seed0 N]
    python run_pair.py generate <pair dir> --sa3 <MLX port dir> [--sa3-python PY] [--model adapter.safetensors]
    python run_pair.py assemble <songs dir> <pair dir> --arm pre|lora --A <A> --B <B> [--no-voice-gate]

Cut points: --choice (the file written by 10_choosing) or --exit/--arrival; without them, prepare finds them itself
(engine_places). --A and --B may be left out only when the pair folder is named <A>-<B>.
generate writes <pair dir>/raw_<arm>/ (arm = pre without a pair model, lora with one); assemble writes final_<arm>/ and
results_<arm>.json. Per exit, the kept render is the first, in seed order, that passes the gates and is not a duplicate.
"""

import argparse, json, os, subprocess, sys, zlib
from pathlib import Path

import soundfile as sf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT / "10_choosing"), str(ROOT / "11_selection")]
from audio import SR
from song import load_song
from places import (
    arrival_in_b,
    describe_b_start,
    phrase_end_exits,
    voice_resume_after,
    zone_options,
)
from skeleton import CONTEXT_S, N2, build_skeleton, save_skeleton, write_json
from guide import make_task, prompt_text, write_guides

MAX_EXITS = 3
EXITS_MIN_APART_S = 2.0  # between the ends of the sung phrases
SEED_BASE = 1020000  # seeds: 1020000 + 1000 · (crc32("A-B") mod 100) + 500 when the script finds the cut points itself


def seeds_for(A, B, engine_mode, k, seeds, seed0=None):
    """The seeds of exit k: seed0 + 10·k + 1 … seed0 + 10·k + n, or a given list + 10·k."""
    g0 = (
        seed0
        if seed0 is not None
        else (
            SEED_BASE + 1000 * (zlib.crc32(f"{A}-{B}".encode()) % 100) + (500 if engine_mode else 0)
        )
    )
    if "," in str(seeds):
        return [int(x) + 10 * k for x in str(seeds).split(",")]
    return [g0 + 10 * k + g for g in range(1, int(seeds) + 1)]


def third_of(t, duration):
    return ["start", "middle", "end"][min(2, int(3 * t / duration))]


def engine_places(A, B, b_start, settings):
    """Cut points found here: arrival = last hand-over of B's intro (10_choosing, arrival_in_b); exits = ends of sung
    phrases of A, the first feasible one per third of A, then up to 3 in all at least 2 s apart."""
    T, rule = arrival_in_b(b_start)
    log = dict(arrival=dict(s=T, rule=rule), tries=[])
    if b_start["bars_before_voice"] < 1.0:
        log["refused"] = (
            f"skeleton not allowed: {b_start['bars_before_voice']} bar of intro "
            "before B's voice, 1 needed"
        )

    cands = phrase_end_exits(A)
    log["candidates"] = cands
    flat = [d for t in ("start", "middle", "end") for d in cands[t]]
    zones = zone_options(b_start, T, settings["units"])
    done = {}

    def attempt(d):
        if d["name"] not in done:
            sk, why = (
                (None, log["refused"])
                if "refused" in log
                else build_skeleton(A, B, d["exit_s"], T, zones, settings)
            )
            done[d["name"]] = sk
            log["tries"].append(
                dict(exit=d["name"], third=d["third"], feasible=sk is not None, reason=why or "")
            )
        return done[d["name"]]

    chosen = []
    for t in ("start", "middle", "end"):
        for d in cands[t]:
            if attempt(d) is not None:
                chosen.append(d)
                break

    for d in flat:
        if len(chosen) >= MAX_EXITS:
            break
        if (
            all(abs(d["voice_end_s"] - c["voice_end_s"]) >= EXITS_MIN_APART_S for c in chosen)
            and attempt(d) is not None
        ):
            chosen.append(d)

    sks = [
        dict(
            done[d["name"]],
            exit_name=d["name"],
            third=d["third"],
            voice_resume_s=d["voice_resume_s"],
            voice_end_s=d["voice_end_s"],
        )
        for d in chosen[:MAX_EXITS]
    ]
    return sks, zones, log


def given_places(A, B, b_start, tA, T, settings):
    """Cut points given: one exit and one arrival."""
    log = dict(arrival=dict(s=T, rule="given"), tries=[])
    zones = zone_options(b_start, T, settings["units"])
    if not zones:
        sk, why = None, (
            f"arrival at {T:.2f} s out of reach of the zone (between B's first beat, "
            f"{b_start['first_beat_s']} s, and 2.2 units after)"
        )
    else:
        sk, why = build_skeleton(A, B, tA, T, zones, settings)
    log["tries"].append(
        dict(exit=f"given exit at {tA:.2f} s", feasible=sk is not None, reason=why or "")
    )

    sks = (
        [
            dict(
                sk,
                exit_name=f"given exit at {tA:.2f} s",
                third=third_of(tA, A.duration),
                voice_resume_s=round(voice_resume_after(A, tA), 2),
            )
        ]
        if sk is not None
        else []
    )
    return sks, zones, log


def prepare(a):
    A, B = load_song(Path(a.songs) / a.A), load_song(Path(a.songs) / a.B)
    # stop now if a song has no genre/instruments for the prompt
    for s in (A, B):
        prompt_text(s)
    W = Path(a.pair_dir)

    W.mkdir(parents=True, exist_ok=True)

    settings = dict(N2)
    if a.choice:
        c = json.load(open(a.choice))
        a.exit, a.arrival = float(c["exit_s"]), float(c["arrival_s"])

    engine = a.exit is None
    b_start = describe_b_start(B)
    sks, zones, log = (
        engine_places(A, B, b_start, settings)
        if engine
        else given_places(A, B, b_start, float(a.exit), float(a.arrival), settings)
    )
    log.update(
        b_start=b_start,
        zones_tried=zones,
        mode="engine" if engine else "given",
        exit=a.exit,
        arrival=a.arrival,
        settings=settings,
    )

    tasks, meta = [], {}
    for k, sk in enumerate(sks):
        save_skeleton(W, sk, k)
        files = write_guides(W, A, sk)
        sk["guide"] = dict(
            canvas=Path(files[0]).name,
            guide=Path(files[1]).name,
            scale=files[2],
            seconds=files[3],
            zone_s=files[4],
        )
        for g in seeds_for(a.A, a.B, engine, k, a.seeds, a.seed0):
            t = make_task(W, A, B, sk, g, f"{a.A}-{a.B}_sk{k}_s{g}", files, settings)
            tasks.append(t)
            meta[t["id"]] = dict(k=k, seed=g)
        print(
            f"skeleton {k}: {sk['exit_name']} → B at {sk['info']['arrival_s']:.2f} s; "
            f"zone {sk['info']['N'] / SR:.2f} s + {sk['info']['m_s']:.2f} s of B repainted",
            flush=True,
        )

    write_json(sks, W / "skeletons.json")
    write_json(log, W / "places.json")
    write_json(meta, W / "tasks_meta.json")
    json.dump(tasks, open(W / "tasks.json", "w"))
    print(
        f"{len(sks)} skeleton(s), {len(tasks)} task(s) → {W / 'tasks.json'}"
        + (
            ""
            if sks
            else " — no feasible skeleton: " + " | ".join(t["reason"] for t in log["tries"])
        )
    )
    return 0 if tasks else 2


def generate(a):
    W = Path(a.pair_dir).resolve()
    arm = "lora" if a.model else "pre"
    py = a.sa3_python or str(Path(a.sa3) / ".venv/bin/python")

    # the generator runs in the environment of the Stable Audio port
    cmd = [
        py,
        str(HERE / "generate.py"),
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


def assemble(a):
    from assemble import assemble_one
    from gates import DUPLICATE_CORR, gates, mel_corr, zone_mel

    W = Path(a.pair_dir)
    arm = a.arm
    sks = json.load(open(W / "skeletons.json"))
    tasks = json.loads((W / "tasks.json").read_text())
    meta = json.load(open(W / "tasks_meta.json"))
    raw, fin = W / f"raw_{arm}", W / f"final_{arm}"
    fin.mkdir(exist_ok=True)
    pa, pb = W.name.split("-", 1) if not a.A else (a.A, a.B)
    A, B = load_song(Path(a.songs) / pa), load_song(Path(a.songs) / pb)

    res = []
    MEL = {}
    for t in tasks:
        k = meta[t["id"]]["k"]
        sk = sks[k]
        info = sk["info"]
        fr = raw / f"{t['id']}.flac"
        r = dict(
            id=t["id"],
            arm=arm,
            k=k,
            seed=t["seed"],
            exit_a_s=round(float(info["tA"]), 2),
            arrival_b_s=float(info["arrival_s"]),
            zone_s=[CONTEXT_S, round(CONTEXT_S + t["zone_s"], 2)],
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

        # every render is kept, even refused
        out, y, v = assemble_one(W, A, sk, t, g)
        ff = fin / f"{t['id']}.flac"
        sf.write(ff, out, SR, subtype="PCM_16")
        r.update(gates(W, out, y, B, sk, t, with_voice=not a.no_voice_gate))
        r["file"] = ff.name
        MEL[t["id"]] = zone_mel(out, info)
        res.append(r)
        print(
            f"{arm} {t['id']}: "
            + ("passes" if r["passes"] else "refused: " + " ; ".join(r["failed"])),
            flush=True,
        )

    # duplicate: zone correlation ≥ 0.94 with an earlier render (seed order), any skeleton
    for i, r in enumerate(res):
        if r["id"] not in MEL:
            continue
        d = [(q["id"], mel_corr(MEL[r["id"]], MEL[q["id"]])) for q in res[:i] if q["id"] in MEL]
        r["duplicate_of"] = next((x for x, c in d if c >= DUPLICATE_CORR), None)
        r["max_corr_with_earlier"] = max((c for _, c in d), default=None)

    kept = {}
    for r in res:
        if r.get("passes") and not r.get("duplicate_of") and r["k"] not in kept:
            kept[r["k"]] = r["id"]

    out_ = dict(
        arm=arm,
        model=a.model_name,
        gates=(
            "entry jump |.| ≤ 1 dB; "
            "no drop ≥ 0.15 s at −20 dB under A up to B's first beat + 0.25 s; "
            "end-of-zone jump within ±1.5 dB of the real B's; no generated voice ≥ 1 s"
        ),
        duplicate_corr=DUPLICATE_CORR,
        renders=res,
        kept_per_place=kept,
        n_pass=sum(bool(r.get("passes")) for r in res),
        voice_gate=not a.no_voice_gate,
    )
    write_json(out_, W / f"results_{arm}.json")
    print(f"assembly {arm}: {out_['n_pass']} of {len(res)} renders pass; kept: {kept}")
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
    p.add_argument("pair_dir")
    p.add_argument("--choice")
    p.add_argument("--exit", type=float)
    p.add_argument("--arrival", type=float)
    p.add_argument("--seeds", default="6")
    p.add_argument("--seed0", type=int)

    g = sub.add_parser("generate")
    g.add_argument("pair_dir")
    g.add_argument("--sa3", required=True)
    g.add_argument("--sa3-python")
    g.add_argument("--model")

    s = sub.add_parser("assemble")
    s.add_argument("songs")
    s.add_argument("pair_dir")
    s.add_argument("--arm", choices=["pre", "lora"], required=True)
    s.add_argument("--no-voice-gate", action="store_true")
    s.add_argument("--A")
    s.add_argument("--B")
    s.add_argument("--model-name", default=None)

    a = ap.parse_args()
    if a.cmd == "prepare" and (a.exit is None) != (a.arrival is None):
        ap.error("--exit and --arrival go together")
    return {"prepare": prepare, "generate": generate, "assemble": assemble}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
