"""Driver of the census: the whole chain on many pairs with nobody in the loop, then the census table.

For every pair of the pairs file: the cut points (10_choosing), then the plan (plan.py, before any generation), then at
each exit the full system (06_full_system), Stable Audio alone and, where the pair has a model, the pair model alone on
the same gap (03_pretrained/hole_repaint.py), and the baselines (02_baselines). Then collect.py,
11_selection/candidates.py, the Audiobox measure of 13_metrics, collect.py again with the PQ values, and census.py.

Generates nothing itself: it calls the step folders through STEP_COMMANDS; a missing script is reported and skipped.

    python run_census.py --pairs-file config.example.json --songs work/songs --sa3 <Stable Audio 3 MLX port> \
        --audiobox-python <python with audiobox_aesthetics> [--dry-run] [--cpu-only] [--only A-B ...]
"""

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[0]

# ---- settings
PY = "python"  # placeholder token, replaced by this interpreter (or --audiobox-python) when a command runs
STEP_COMMANDS = {
    "choose": "{py} 10_choosing/choose.py --songs {songs} --pair {key} --out {pairs}",
    "full_prepare": "{py} 06_full_system/run_pair.py prepare {songs} {A} {B} {fdir} --exit {exit_s} --arrival {arrival_s} "
    "--seed0 {seed0_F} --seeds {n_seeds}",
    "full_generate": "{py} 06_full_system/run_pair.py generate {fdir} --sa3 {sa3}{model_opt}",
    "full_assemble": "{py} 06_full_system/run_pair.py assemble {songs} {fdir} --arm {arm} --A {A} --B {B}",
    "hole_prepare": "{py} 03_pretrained/hole_repaint.py prepare {songs} {A} {B} {hdir} --exit {exit_s} --arrival {arrival_s} "
    "--zone {zone_s} --seeds {seeds}",
    "hole_generate": "{py} 03_pretrained/hole_repaint.py generate {hdir} --sa3 {sa3}{hole_model_opt}",
    "hole_assemble": "{py} 03_pretrained/hole_repaint.py assemble {songs} {A} {B} {hdir} --arm {hole_arm}",
    "baselines": "{py} 02_baselines/baselines.py --songs {songs} --pairs {pairs} --pair {key}",
    "audiobox": "{py} 13_metrics/audiobox_measure.py --clips {census}/candidates/candidates.csv --out {census}/measures",
}
FULL_ARM = {True: "lora", False: "pre"}  # the full system's arm: with or without the pair's model


def q(x):
    return shlex.quote(str(x))


def run(cmd, dry, log, python=None):
    """Run one step from the repository root; a missing script is reported, not fatal."""
    argv = shlex.split(cmd)
    argv[0] = python or sys.executable
    if not (ROOT / argv[1]).exists():
        log.append(dict(cmd=cmd, status="missing step"))
        print("MISSING", cmd, flush=True)
        return 1
    print(("DRY " if dry else "RUN ") + cmd, flush=True)
    if dry:
        log.append(dict(cmd=cmd, status="dry run"))
        return 0
    code = subprocess.run(argv, cwd=ROOT, stdin=subprocess.DEVNULL).returncode
    log.append(dict(cmd=cmd, status=code))
    return code


def full_zone_s(fdir, dry):
    """Zone length of the full system at this exit: a single value for all its tasks."""
    tasks = ROOT / fdir / "tasks.json"
    if dry and not tasks.exists():
        return "<zone of 06_full_system tasks.json>"
    lengths = {round(t["zone_s"], 4) for t in json.load(open(tasks))}
    assert len(lengths) == 1, lengths
    return lengths.pop()


def fields(pair, e, a):
    """Everything a command template needs, for one pair and one exit (seed0 such that the seeds are the plan's)."""
    pair_dir = Path(a.pairs) / pair["key"]
    return dict(
        py=PY,
        songs=q(a.songs),
        pairs=q(a.pairs),
        sa3=q(a.sa3),
        key=pair["key"],
        A=pair["A"],
        B=pair["B"],
        exit_s=e["exit_s"],
        arrival_s=pair["arrival_s"],
        n_seeds=len(e["seeds_F"]),
        seed0_F=e["seeds_F"][0] - 1,
        arm=FULL_ARM[bool(pair["final_model"])],
        model_opt=f" --model {q(pair['final_model'])}" if pair["final_model"] else "",
        fdir=q(pair_dir / f"06_full_system/s{e['k']}"),
        raw_fdir=pair_dir / f"06_full_system/s{e['k']}",
        gdir=q(pair_dir / f"03_pretrained/s{e['k']}"),
        pdir=q(pair_dir / f"05_pair_model/s{e['k']}"),
    )


def hole_fields(f, seeds, model):
    """03_pretrained/hole_repaint.py for G (no model, arm pre) or P (the pair model, arm lora)."""
    return dict(
        f,
        seeds=",".join(map(str, seeds)),
        hdir=f["pdir"] if model else f["gdir"],
        hole_model_opt=f" --model {q(model)}" if model else "",
        hole_arm="lora" if model else "pre",
    )


def generate_pair(pair, a, log):
    gpu = not a.cpu_only  # --cpu-only: prepare everything, generate nothing
    for e in pair["exits"]:
        f = fields(pair, e, a)
        for step in ("full_prepare",) + (("full_generate", "full_assemble") if gpu else ()):
            run(STEP_COMMANDS[step].format(**f), a.dry_run, log)
        f["zone_s"] = full_zone_s(f["raw_fdir"], a.dry_run)
        systems = [(e["seeds_G"], None)] + (
            [(e["seeds_P"], pair["pair_model"])] if pair["has_model"] else []
        )
        for seeds, model in systems:
            h = hole_fields(f, seeds, model)
            for step in ("hole_prepare",) + (("hole_generate", "hole_assemble") if gpu else ()):
                run(STEP_COMMANDS[step].format(**h), a.dry_run, log)
    run(
        STEP_COMMANDS["baselines"].format(
            py=PY, songs=q(a.songs), pairs=q(a.pairs), key=pair["key"]
        ),
        a.dry_run,
        log,
    )


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--pairs-file", default=str(HERE / "config.example.json"))
    ap.add_argument("--songs", default="work/songs")
    ap.add_argument("--pairs", default="work/pairs")
    ap.add_argument("--sa3", required=True, help="Stable Audio 3 MLX port (03, 05, 06)")
    ap.add_argument(
        "--audiobox-python", default=None, help="python of an environment with audiobox_aesthetics"
    )
    ap.add_argument("--out", default="work/census")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument(
        "--cpu-only",
        action="store_true",
        help="cut points, plan, guides, tasks and references only (no Stable Audio)",
    )
    ap.add_argument(
        "--only",
        nargs="*",
        default=None,
        help="run only these pair keys (the plan still numbers all pairs)",
    )
    a = ap.parse_args()
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    log = []
    census, plan_f, rec_f = q(out), q(out / "plan.json"), q(out / "records.json")
    # 1. cut points first, for every pair: the plan is written before any render
    for key in [
        p["key"] for p in json.load(open(a.pairs_file))["pairs"] if not a.only or p["key"] in a.only
    ]:
        run(
            STEP_COMMANDS["choose"].format(py=PY, songs=q(a.songs), pairs=q(a.pairs), key=key),
            a.dry_run,
            log,
        )
    run(
        f"{PY} 15_census/plan.py --pairs {q(a.pairs_file)} --places {q(a.pairs)} --songs {q(a.songs)} --out {plan_f}",
        a.dry_run,
        log,
    )
    if not (out / "plan.json").exists():
        print("no plan: the per-pair commands cannot be listed")
        return
    # 2. generation and references, pair by pair, exit by exit
    for pair in json.load(open(out / "plan.json"))["pairs"]:
        if not a.only or pair["key"] in a.only:
            generate_pair(pair, a, log)
    if a.cpu_only:
        json.dump(log, open(out / "run_log.json", "w"), indent=1, default=str)
        return
    # 3. records, candidates, Audiobox on the zone, records with PQ, census
    collect = (
        f"{PY} 15_census/collect.py --plan {plan_f} --series census "
        f"--f-results {q(a.pairs + '/{key}/06_full_system/s{k}/results_{arm}.json')} "
        f"--gp-results {q(a.pairs + '/{key}/{system_dir}/s{k}/results_{arm}.json')} --out {rec_f}"
    )
    run(collect, a.dry_run, log)
    run(
        f"{PY} 11_selection/candidates.py --records {rec_f} --out {census}/candidates --series census",
        a.dry_run,
        log,
    )
    run(
        STEP_COMMANDS["audiobox"].format(py=PY, census=census),
        a.dry_run,
        log,
        python=a.audiobox_python,
    )
    run(collect + f" --audiobox {census}/measures/audiobox.json", a.dry_run, log)
    run(
        f"{PY} 15_census/census.py --plan {plan_f} --records {rec_f} --out-dir {census}",
        a.dry_run,
        log,
    )
    json.dump(log, open(out / "run_log.json", "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
