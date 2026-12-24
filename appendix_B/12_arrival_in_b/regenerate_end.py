"""Variant C at the arrival in B: the last 2 seconds of the zone are regenerated 3 times.

After the full system's 8 denoising steps, and before decoding: 3 times, the last 2 seconds of the zone are noised again to the
level 0.5 and denoised again (same model, texts and branch weights; the generator's schedule restarted at 0.5). The rest of the
latent is held to the latent of the previous pass, noised to the current level, the way the full system holds the guide.

    python regenerate_end.py prepare  <control pair dir> <new pair dir> --seeds 11,12,13 [--suffix _end]
    python regenerate_end.py generate <tasks.json> <output dir> --sa3 <MLX port dir> --main-python <python of the main environment>
                                      [--model adapter.safetensors [strength]] [--passes 3]
    python regenerate_end.py fidelity <tasks.json> <output dir of a run with --passes 0> <raw dir of the full system for the same tasks>
    then: python ../../06_full_system/run_pair.py assemble <songs dir> <new pair dir> --arm pre|lora --A <A> --B <B>
`generate` runs in the environment of the Stable Audio 3 MLX port, like 06_full_system/generate.py; its output dir is
<new pair dir>/raw_pre or raw_lora. `fidelity` is the guard: with 0 pass, this sampler must give back the raw render of the
full system (correlation over the zone above 0.99).
"""

import os

# never download anything from this script
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import argparse, json, math, shutil, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "06_full_system")]
from generate import (  # noqa: E402
    DISK_MIN_GB,
    MEMORY_STOP_GB,
    STEPS,
    Generator,
    branch_weights,
    rss_gb,
    save_flac,
)
from pair_folder import clone_pair_folder, parse_seeds, write_tasks  # noqa: E402

END_PASSES = 3  # how many times the end is regenerated
END_SIGMA = 0.5  # noise level the end is brought back to
END_SECONDS = 2.0  # the last 2 seconds of the zone
# the guard: with 0 pass, zone correlation with the full system's raw render above 0.99
FIDELITY_MIN_CORR = 0.99


class EndRegenerator(Generator):
    def generate(self, task, lora_specs=None, stats=None, tmp=None, passes=END_PASSES):
        import numpy as np

        mx, G = self.mx, self.G
        dtype = mx.float16
        seconds, steps, seed = task["seconds"], task.get("steps", STEPS), task["seed"]

        # guide and canvas in the latent; s0..s1 is the zone with its overlap
        T_lat = max(1, math.ceil(seconds * self.SR / self.SPL))
        ctx = self.encode(task["canvas"], T_lat, dtype)
        a2a = self.encode(task["guide"], T_lat, dtype)
        ov, ca_s, L = task["overlap_s"], task["context_a_s"], task["zone_s"]
        f = lambda s: int(round(s * self.SR / self.SPL))
        s0, s1 = max(0, f(ca_s - ov)), min(T_lat, f(ca_s + L + ov))

        # what each text branch (A, J, B) is told to keep
        keep = {k: np.zeros((1, 1, T_lat), np.float32) for k in "AJB"}
        keep["J"][..., :s0] = 1
        keep["J"][..., s1:] = 1
        keep["A"][..., :s0] = 1
        keep["B"][..., s1:] = 1

        lac = {}
        for k, m in keep.items():
            km = mx.array(m)
            lac[k] = (
                mx.concatenate([km, ctx.astype(mx.float32) * km], axis=1)
                .transpose(0, 2, 1)
                .astype(dtype)
            )
        conds = {k: self.text_cond(task["prompts"][k], seconds, dtype, lora_specs) for k in "AJB"}

        # position in the zone and noise map, one value per latent frame
        fr = np.arange(T_lat) + 0.5
        p = (fr - ca_s * self.SR / self.SPL) / (L * self.SR / self.SPL)
        tc_s = (np.arange(T_lat) + 0.5) * self.SPL / self.SR
        nmap = np.interp(
            tc_s, np.arange(len(task["noise_map"])) * 0.05, np.array(task["noise_map"], np.float32)
        )
        sig_max = float(nmap.max())

        # the schedule, and the step at which each frame is released from the guide
        dit, _ = G.get_dit("medium", T_lat, dtype, lora_specs=lora_specs, num_steps=steps)
        plan = getattr(dit, "_lora_plan", None)
        sig = G.build_pingpong_schedule(steps, sigma_max=sig_max, use_logsnr_shift=True)

        S = np.array([float(u) for u in sig])
        cm = np.minimum.accumulate(S)
        ok_ = cm[None, :] <= nmap[:, None] + 1e-6
        release = np.where(ok_.any(1), ok_.argmax(1), len(S)).astype(np.float32)
        release_m = mx.array(release.reshape(1, 1, T_lat))

        # starting point: the guide noised to the highest level of the map
        pure = mx.random.normal((1, 256, T_lat), dtype=dtype, key=mx.random.key(seed))
        x = a2a * (1.0 - sig_max) + pure * sig_max
        mx.eval(x)
        key = mx.random.key(seed + 1)

        imp = task.get("impose")
        imp_steps = set(imp["steps"]) if imp else set()
        t_imp = 0.0

        def denoise(x, i, tc):
            """One call of the model at step i: the clean estimate, blended over the text branches A, J, B."""
            Wt = {
                k: w
                for k, w in branch_weights(task["scheme"], p, i, steps).items()
                if w.max() > 1e-4
            }
            ks = list(Wt)
            n = len(ks)
            tt = tc * mx.ones((n,), dtype=dtype)
            v = dit(
                mx.concatenate([x] * n, 0) if n > 1 else x,
                tt,
                mx.concatenate([conds[k][0] for k in ks], 0),
                mx.concatenate([conds[k][1] for k in ks], 0),
                local_add_cond=mx.concatenate([lac[k] for k in ks], 0),
            )
            if n > 1:
                wm = mx.array(np.stack([Wt[k] for k in ks])[:, None, :].astype(np.float32))
                v = (v.astype(mx.float32) * wm).sum(axis=0, keepdims=True).astype(dtype)
            return x - tc.astype(dtype) * v

        # main pass: the full system, unchanged (noise map, imposed drums at steps 2, 4, 6)
        for i in range(steps):
            if plan is not None:
                plan.sync(i)
            tc, tn = sig[i], sig[i + 1]
            den = denoise(x, i, tc)
            if i in imp_steps and i < steps - 1:
                t0 = time.time()
                mx.eval(den)
                den = self.impose_drums(den, task, i, seconds, T_lat, dtype, tmp)
                t_imp += time.time() - t0
            if i < steps - 1 and float(tn) > 0:
                key, sub = mx.random.split(key)
                x = (1.0 - tn).astype(dtype) * den + tn.astype(dtype) * mx.random.normal(
                    x.shape, dtype=dtype, key=sub
                )
                held = (release_m > i).astype(dtype)
                x = (
                    held * (a2a * (1.0 - tn).astype(dtype) + pure * tn.astype(dtype))
                    + (1 - held) * x
                )
            else:
                x = den
            mx.eval(x)

        # extra passes: the last END_SECONDS of the zone noised again to END_SIGMA then denoised;
        # the rest held to the latent of the pass before
        r0, r1 = max(0, f(ca_s + L - END_SECONDS)), min(T_lat, f(ca_s + L))
        end = np.zeros((1, 1, T_lat), np.float32)
        end[..., r0:r1] = 1
        end_m = mx.array(end).astype(dtype)
        sig_end = G.build_pingpong_schedule(steps, sigma_max=END_SIGMA, use_logsnr_shift=True)
        for q in range(passes):
            x0 = x
            key_q = mx.random.key(seed + 1000 * (q + 1))
            noise = mx.random.normal(x.shape, dtype=dtype, key=key_q)

            s_ = sig_end[0]
            x = (
                end_m * ((1.0 - s_).astype(dtype) * x0 + s_.astype(dtype) * noise)
                + (1 - end_m) * x0
            )
            mx.eval(x)

            for i in range(steps):
                if plan is not None:
                    plan.sync(i)
                tc, tn = sig_end[i], sig_end[i + 1]
                den = denoise(x, i, tc)
                if i < steps - 1 and float(tn) > 0:
                    key_q, sub = mx.random.split(key_q)
                    x = (1.0 - tn).astype(dtype) * den + tn.astype(dtype) * mx.random.normal(
                        x.shape, dtype=dtype, key=sub
                    )
                    x = end_m * x + (1 - end_m) * (
                        (1.0 - tn).astype(dtype) * x0 + tn.astype(dtype) * noise
                    )
                else:
                    x = end_m * den + (1 - end_m) * x0
                mx.eval(x)

        # outside the zone the canvas is put back before decoding
        if stats is not None:
            stats["imposition_s"] = round(t_imp, 1)
        m = mx.array(keep["J"]).astype(dtype)
        x = ctx * m + x * (1 - m)
        return self.decode(x, seconds)


def prepare(a):
    """The control's tasks at the given seeds, unchanged but for their name, in a folder of their own (the full system's assembly then
    writes its results there without touching the control's)."""
    tasks, meta, _ = clone_pair_folder(a.witness_dir, a.new_dir, parse_seeds(a.seeds), a.suffix)
    write_tasks(a.new_dir, tasks, meta)
    print(f"{len(tasks)} task(s) → {Path(a.new_dir) / 'tasks.json'}")
    return 0


def generate(a):
    """Same loop as 06_full_system/generate.py:main, with the sampler above."""
    tasks = json.loads(Path(a.tasks).resolve().read_text())
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "tmp"
    tmp.mkdir(exist_ok=True)

    specs = (
        [
            {
                "path": str(Path(a.model[0]).resolve()),
                "strength": float(a.model[1]) if len(a.model) > 1 else 1.0,
                "steps": None,
            }
        ]
        if a.model
        else None
    )

    gen = EndRegenerator(a.sa3, a.main_python)
    for task in tasks:
        dst = out / f"{task['id']}.flac"
        if dst.exists():
            continue
        if shutil.disk_usage(out).free / 1e9 < DISK_MIN_GB:
            print("stop: disk", flush=True)
            break

        st = {}
        t0 = time.time()
        save_flac(dst, gen.generate(task, specs, st, tmp, passes=a.passes), gen.SR)
        r = rss_gb()
        print(
            f"ok {task['id']} {time.time() - t0:.1f}s imposition {st.get('imposition_s', 0)}s "
            f"passes {a.passes} rss {r:.1f} GB",
            flush=True,
        )
        if r > MEMORY_STOP_GB:
            print("stop: memory", flush=True)
            break
    return 0


def zone_correlation(task, new_file, old_file):
    """Waveform correlation of two raw renders of one task over its zone (mono)."""
    import numpy as np, soundfile as sf

    x, sr = sf.read(new_file, dtype="float32", always_2d=True)
    y, _ = sf.read(old_file, dtype="float32", always_2d=True)
    i0, i1 = int(task["context_a_s"] * sr), int((task["context_a_s"] + task["zone_s"]) * sr)
    return float(np.corrcoef(x[i0:i1].mean(1), y[i0:i1].mean(1))[0, 1])


def fidelity(a):
    """The guard: each render made with 0 pass against the full system's raw render of the same task.
    tasks_meta.json, beside tasks.json, gives the name of the control's task (written by `prepare`).
    """
    tasks = json.loads(Path(a.tasks).read_text())
    meta = json.load(open(Path(a.tasks).parent / "tasks_meta.json"))
    rows = []

    for t in tasks:
        new = Path(a.out) / f"{t['id']}.flac"
        old = Path(a.recipe_raw) / f"{meta[t['id']].get('witness_id', t['id'])}.flac"
        if not new.exists() or not old.exists():
            rows.append(dict(id=t["id"], correlation=None, faithful=False))
            continue

        c = zone_correlation(t, new, old)
        rows.append(dict(id=t["id"], correlation=c, faithful=c > FIDELITY_MIN_CORR))
        print(
            f"fidelity {t['id']}: {c:.6f} "
            f"({'faithful' if c > FIDELITY_MIN_CORR else 'NOT faithful'})"
        )

    ok = bool(rows) and all(r["faithful"] for r in rows)
    json.dump(
        dict(threshold=FIDELITY_MIN_CORR, renders=rows, faithful=ok),
        open(Path(a.out) / "fidelity.json", "w"),
        indent=1,
    )
    return 0 if ok else 3


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare")
    p.add_argument("witness_dir")
    p.add_argument("new_dir")
    p.add_argument("--seeds", required=True)
    p.add_argument("--suffix", default="_end")

    g = sub.add_parser("generate")
    g.add_argument("tasks")
    g.add_argument("out")
    g.add_argument("--sa3", required=True)
    g.add_argument("--main-python", required=True)
    g.add_argument("--model", nargs="+", help="adapter .safetensors [strength, default 1.0]")
    g.add_argument("--passes", type=int, default=END_PASSES)

    f = sub.add_parser("fidelity")
    f.add_argument("tasks")
    f.add_argument("out")
    f.add_argument("recipe_raw")

    a = ap.parse_args()
    return {"prepare": prepare, "generate": generate, "fidelity": fidelity}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
