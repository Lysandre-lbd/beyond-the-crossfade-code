"""The repaint: Stable Audio 3 (medium, MLX port) regenerates the zone of the guide, following the noise map, with text
branches blended along the zone and, optionally, a pair model (LoRA adapter). At denoising steps 2, 4 and 6 the drums of
the clean estimate are replaced by the skeleton's real drums (impose_drums.py, in the main environment).

A frame of the zone is held (reset to the guide noised at the current level) until the schedule's running minimum
reaches its map value, then released for good. With a flat map at the maximum, this is plain inpainting.

Runs in the environment of the Stable Audio 3 MLX port; called by run_pair.py generate:
    python generate.py <tasks.json> <output dir> --sa3 <MLX port dir> --main-python <python of the main environment> [--model adapter.safetensors [strength]]
"""

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # never download anything from this script
import argparse, json, math, shutil, subprocess, sys, time
from pathlib import Path

STEPS = 8  # denoising steps
SAMPLE_RATE_LATENT = None  # set from the port after import
DISK_MIN_GB = 4.5  # stop before the disk fills
MEMORY_STOP_GB = 26.0  # stop if this process grows past it
HERE = Path(__file__).resolve().parent


def load_port(mlx_dir):
    """Import the port's generation module (it works from the port folder)."""
    mlx_dir = Path(mlx_dir).resolve()
    sys.path[:0] = [str(mlx_dir / "scripts"), str(mlx_dir)]
    os.chdir(mlx_dir)
    import mlx.core as mx

    mx.set_cache_limit(2 * 2**30)
    import sa3_gradio as G
    from models.defs.lora_merge import apply_conditioner_lora

    return mx, G, apply_conditioner_lora


def smooth(x):
    import numpy as np

    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def branch_weights(scheme, p, step, steps):
    """Per-latent weights of the text branches A, J, B (they sum to 1). p = 0 at A's exit, 1 at the end of the zone.
    R<k>: B's weight ramps up (smoothstep over half the zone) around k % of the zone.
    Other schemes (J, M2, M2e, M3) are alternatives the final settings do not use."""
    import numpy as np

    one = np.ones_like(p)
    if scheme == "J" or (scheme == "M2e" and step >= steps // 2):
        return {"J": one}
    if scheme in ("M2", "M2e"):
        wb = smooth(p)
        return {"A": 1 - wb, "B": wb}
    if scheme == "M3":
        wa, wb = 1 - smooth(p / 0.35), smooth((p - 0.65) / 0.35)
        return {"A": wa, "J": np.clip(1 - wa - wb, 0, 1), "B": wb}
    if scheme.startswith("R"):
        c = int(scheme[1:]) / 100
        wb = smooth((p - c) / 0.5 + 0.5)
        return {"A": 1 - wb, "B": wb}
    raise ValueError(scheme)


class Generator:
    def __init__(self, mlx_dir, main_python):
        self.mx, self.G, self.apply_conditioner_lora = load_port(mlx_dir)
        self.SR, self.SPL = self.G.SAMPLE_RATE, self.G.SAMPLES_PER_LATENT
        self.main_python = main_python
        self._cond = {}

    def encode(self, path, T_lat, dtype):
        """Audio file → latents (codec same-l), padded or cut to T_lat."""
        G, mx = self.G, self.mx
        enc_model, pad_mod = G.get_encoder("same-l")
        enc_T = T_lat
        if (T_lat * 16) % pad_mod != 0:
            enc_T = math.ceil((T_lat * 16) / pad_mod) * pad_mod // 16
        import numpy as np

        n = enc_T * self.SPL
        a = G.read_audio_any(str(path))
        a = a[:, :n] if a.shape[-1] >= n else np.pad(a, ((0, 0), (0, n - a.shape[-1])))
        lat = enc_model(mx.array(G.patch_audio(a[None, ...], patch_size=256)))[..., :T_lat]
        mx.eval(lat)
        return lat.astype(dtype)

    def text_cond(self, prompt, seconds, dtype, lora_specs):
        """T5Gemma prompt embedding + "seconds" conditioner; with an adapter, the conditioner gets its delta."""
        G, mx = self.G, self.mx
        key = (prompt, seconds, G._lora_sig(lora_specs, 0) if lora_specs else None)
        if key not in self._cond:
            enc = G.get_t5()
            e, m = enc.encode([prompt], max_len=256)
            pad, secs = G.get_conditioner("medium")
            if lora_specs:
                import copy

                W_lora, n = self.apply_conditioner_lora(secs.W, lora_specs)
                if n:
                    secs = copy.copy(secs)
                    secs.W = W_lora
            ep = G.apply_prompt_padding(e.astype(dtype), m, pad.astype(dtype))
            se = secs(seconds).astype(dtype)
            ca, gc = mx.concatenate([ep, se], axis=1), se[:, 0, :]
            mx.eval(ca, gc)
            self._cond[key] = (ca, gc)
        return self._cond[key]

    def decode(self, x, seconds):
        """Latents → audio (codec same-l, chunked when long)."""
        import numpy as np

        G, mx = self.G, self.mx
        dec, chunk_fn, (chunk, ovl) = G.get_decoder("same-l")
        lf = x.astype(mx.float32)
        T_lat = x.shape[-1]
        if T_lat > chunk + 2 * ovl:
            pt = chunk_fn(dec, lf, chunk, ovl)
        elif T_lat % 2 == 0:
            pt = dec(lf)
        else:
            pt = chunk_fn(dec, lf, 2, 2)
        au = G.patched_decode(pt, patch_size=256, channels=2)
        mx.eval(au)
        y = np.array(au.astype(mx.float32))[0]
        return y[..., : int(round(seconds * self.SR))]

    def impose_drums(self, den, task, step, seconds, T_lat, dtype, tmp):
        """Decode the clean estimate, swap its drums (impose_drums.py), re-encode."""
        import soundfile as sf

        y = self.decode(den, seconds)
        fi, fo = tmp / f"{task['id']}_step{step}_in.wav", tmp / f"{task['id']}_step{step}_out.wav"
        sf.write(fi, y.T, self.SR, subtype="FLOAT")
        imp = task["impose"]
        subprocess.run(
            [
                self.main_python,
                "-I",
                str(HERE / "impose_drums.py"),
                str(fi),
                imp["drums"],
                str(fo),
                str(imp["start_s"]),
                str(imp["end_s"]),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        den = self.encode(str(fo), T_lat, dtype)
        fi.unlink(missing_ok=True)
        fo.unlink(missing_ok=True)
        return den

    def generate(self, task, lora_specs=None, stats=None, tmp=None):
        """One render of one task."""
        import numpy as np

        mx, G = self.mx, self.G
        dtype = mx.float16
        seconds, steps, seed = task["seconds"], task.get("steps", STEPS), task["seed"]
        T_lat = max(1, math.ceil(seconds * self.SR / self.SPL))
        ctx = self.encode(task["canvas"], T_lat, dtype)
        a2a = self.encode(task["guide"], T_lat, dtype)

        # what each branch keeps of the canvas: J keeps both sides, A only the left (A),
        # B only the right (B); the zone ± 1 s is generated
        ov, ca_s, L = task["overlap_s"], task["context_a_s"], task["zone_s"]
        f = lambda s: int(round(s * self.SR / self.SPL))
        s0, s1 = max(0, f(ca_s - ov)), min(T_lat, f(ca_s + L + ov))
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
        fr = np.arange(T_lat) + 0.5
        p = (fr - ca_s * self.SR / self.SPL) / (L * self.SR / self.SPL)

        # the noise map, interpolated from its 0.05 s grid onto the latent frames
        tc_s = (np.arange(T_lat) + 0.5) * self.SPL / self.SR
        nmap = np.interp(
            tc_s, np.arange(len(task["noise_map"])) * 0.05, np.array(task["noise_map"], np.float32)
        )

        sig_max = float(nmap.max())
        dit, _ = G.get_dit("medium", T_lat, dtype, lora_specs=lora_specs, num_steps=steps)
        plan = getattr(dit, "_lora_plan", None)
        sig = G.build_pingpong_schedule(steps, sigma_max=sig_max, use_logsnr_shift=True)

        # first step at which each frame is released (see the module docstring)
        S = np.array([float(u) for u in sig])
        cm = np.minimum.accumulate(S)
        ok_ = cm[None, :] <= nmap[:, None] + 1e-6
        release = np.where(ok_.any(1), ok_.argmax(1), len(S)).astype(np.float32)
        release_m = mx.array(release.reshape(1, 1, T_lat))

        pure = mx.random.normal((1, 256, T_lat), dtype=dtype, key=mx.random.key(seed))
        x = a2a * (1.0 - sig_max) + pure * sig_max
        mx.eval(x)

        key = mx.random.key(seed + 1)
        imp = task.get("impose")
        imp_steps = set(imp["steps"]) if imp else set()
        t_imp = 0.0
        for i in range(steps):
            if plan is not None:
                plan.sync(i)
            tc, tn = sig[i], sig[i + 1]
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

            den = x - tc.astype(dtype) * v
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

        if stats is not None:
            stats["imposition_s"] = round(t_imp, 1)

        m = mx.array(keep["J"]).astype(dtype)
        x = ctx * m + x * (1 - m)
        return self.decode(x, seconds)


def save_flac(path, y, sr):
    """16-bit FLAC, written to a .part file then renamed."""
    import numpy as np, soundfile as sf

    tmp = Path(str(path) + ".part")
    sf.write(str(tmp), np.clip(y.T, -1, 1), sr, subtype="PCM_16", format="FLAC")
    tmp.replace(path)


def rss_gb():
    out = subprocess.run(
        ["ps", "-o", "rss=", "-p", str(os.getpid())], capture_output=True, text=True
    ).stdout
    return float(out.strip() or 0) / 1048576


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("tasks")
    ap.add_argument("out")
    ap.add_argument("--sa3", required=True)
    ap.add_argument("--main-python", required=True)
    ap.add_argument("--model", nargs="+", help="adapter .safetensors [strength, default 1.0]")
    a = ap.parse_args()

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

    gen = Generator(a.sa3, a.main_python)
    for task in tasks:
        dst = out / f"{task['id']}.flac"
        if dst.exists():
            continue
        if shutil.disk_usage(out).free / 1e9 < DISK_MIN_GB:
            print("stop: disk", flush=True)
            break

        st = {}
        t0 = time.time()
        save_flac(dst, gen.generate(task, specs, st, tmp), gen.SR)
        r = rss_gb()
        print(
            f"ok {task['id']} {time.time() - t0:.1f}s "
            f"imposition {st.get('imposition_s', 0)}s rss {r:.1f} GB",
            flush=True,
        )
        if r > MEMORY_STOP_GB:
            print("stop: memory", flush=True)
            break


if __name__ == "__main__":
    main()
