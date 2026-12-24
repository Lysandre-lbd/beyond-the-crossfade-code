"""Overfit a DoRA adapter of Stable Audio 3 on two songs (the "pair model").

Phase 1 (steps 0 -> 4,000) runs the LoRA trainer of the Stable Audio 3 MLX port, unchanged. Phases 2 (-> 6,000)
and 3 (-> 8,000) run the masked trainer built by make_masked_trainer.py (weights: interlude_mask.py).
The short model is phase 1 stopped at step 2,000.

Usage:
  python train_pair_model.py encode <sa3_mlx_dir> <data_dir>
  python train_pair_model.py train  <sa3_mlx_dir> <data_dir> <out_dir> <run_name> [--steps 2000] [--phases 1]
                                       [--resume ckpt.safetensors --first-step N --start-phase 2|3]
<sa3_mlx_dir> is the folder of the installed Stable Audio 3 MLX port (it holds scripts/ and models/).
"""

import argparse
import glob
import os
import subprocess
import sys
from pathlib import Path

# ---- settings, passed as they are to the port's scripts
DIT = "medium"
DIT_WEIGHTS = "models/mlx/dit_medium-base_f16.npz"
CODEC = "same-l"
LEARNING_RATE = "0.0001"
ADAPTER = "dora-rows"
RANK = "16"
CROP_LATENTS = "646"  # 60 s
SEED = "42"
CHECKPOINT_EVERY = "1000"
# (name suffix, trainer, last step, environment of the masked trainer); "p3_P90": name suffix of the phase-3 run
PHASES = [
    ("p1", "port", 4000, {}),
    ("p2", "masked", 6000, {"INTERLUDE_MASK_PHASE": "2"}),
    ("p3_P90", "masked", 8000, {"INTERLUDE_MASK_PHASE": "3"}),
]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def run(cmd, cwd, log, env=None):
    """Run one tool and keep its full output next to the model (the trainer prints its loss there)."""
    print(" ".join(str(c) for c in cmd))
    with open(log, "w") as f:
        return subprocess.run(
            [str(c) for c in cmd],
            cwd=cwd,
            stdout=f,
            stderr=subprocess.STDOUT,
            env=dict(os.environ, HF_HUB_OFFLINE="1", **(env or {})),
        ).returncode


def encode(sa3, data):
    """Encode every chunk once into latents, so training never runs the codec (port script)."""
    return run(
        [
            sa3 / ".venv/bin/python",
            "scripts/pre_encode_mlx.py",
            "--audio-dir",
            data / "audio",
            "--output-dir",
            data / "latents",
            "--codec",
            CODEC,
        ],
        sa3,
        data / "encode.log",
    )


def trainer_path(sa3, kind, out):
    """The port's trainer as installed, or the masked trainer built from it into the output folder."""
    if kind == "port":
        return sa3 / "scripts/lora_train_mlx.py"
    from make_masked_trainer import make

    return make(sa3, out / "masked_trainer.py")


def checkpoint_at(save_dir, step):
    found = glob.glob(str(save_dir / "*" / "checkpoints" / f"*step={step}-*.safetensors"))
    return Path(found[0]) if found else None


def train_phase(sa3, data, out, run_name, kind, last_step, env, resume=None, first_step=0):
    """One phase: the trainer's arguments; resume from the previous phase's last checkpoint."""
    save = out / f"lora_{run_name}"
    cmd = [
        sa3 / ".venv/bin/python",
        trainer_path(sa3, kind, out),
        "--dit",
        DIT,
        "--dit-weights",
        sa3 / DIT_WEIGHTS,
        "--latents-dir",
        data / "latents",
        "--prompt-config",
        data / "prompt_config.json",
        "--lr",
        LEARNING_RATE,
        "--adapter-type",
        ADAPTER,
        "--rank",
        RANK,
        "--max-steps",
        str(last_step),
        "--checkpoint-every",
        CHECKPOINT_EVERY,
        "--latent-crop-length",
        CROP_LATENTS,
        "--seed",
        SEED,
        "--name",
        f"lora_{run_name}",
        "--save-dir",
        save,
    ]
    if resume:
        epoch = resume.name.split("epoch=")[1].split(".")[0]
        cmd += [
            "--lora-ckpt-path",
            resume,
            "--step-offset",
            str(first_step),
            "--epoch-offset",
            epoch,
        ]
    if kind == "masked":
        env = dict(env, SA3_SCRIPTS=str(sa3 / "scripts"), PAIR_MODEL_DIR=str(HERE))
    code = run(cmd, sa3, out / f"train_{run_name}.log", env)
    ckpt = checkpoint_at(save / f"lora_{run_name}", last_step)
    if code != 0 or ckpt is None:
        raise SystemExit(
            f"phase {run_name} failed (code {code}); see {out / f'train_{run_name}.log'}"
        )
    return ckpt


def train(sa3, data, out, run_name, steps, n_phases, resume=None, first=0, start_phase=1):
    """Phases in order; steps cuts the last phase run; resume, first and start_phase restart from a checkpoint."""
    out.mkdir(parents=True, exist_ok=True)
    ckpt = resume
    for suffix, kind, last, env in PHASES[start_phase - 1 : n_phases]:
        last = min(last, steps)
        ckpt = train_phase(sa3, data, out, f"{run_name}_{suffix}", kind, last, env, ckpt, first)
        print(f"phase {suffix}: {ckpt}")
        first = last
        if last >= steps:
            break
    (out / "model.txt").write_text(str(ckpt) + "\n")
    return ckpt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["encode", "train"])
    p.add_argument("sa3_mlx_dir")
    p.add_argument("data_dir")
    p.add_argument("out_dir", nargs="?")
    p.add_argument("run_name", nargs="?")
    p.add_argument("--steps", type=int, default=8000)
    p.add_argument("--phases", type=int, default=3)
    p.add_argument("--resume")
    p.add_argument("--first-step", type=int, default=0)
    p.add_argument("--start-phase", type=int, default=1)
    a = p.parse_args()
    sa3, data = Path(a.sa3_mlx_dir).resolve(), Path(a.data_dir).resolve()
    if a.command == "encode":
        sys.exit(encode(sa3, data))
    train(
        sa3,
        data,
        Path(a.out_dir).resolve(),
        a.run_name,
        a.steps,
        a.phases,
        Path(a.resume).resolve() if a.resume else None,
        a.first_step,
        a.start_phase,
    )


if __name__ == "__main__":
    main()
