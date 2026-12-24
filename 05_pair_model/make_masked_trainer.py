"""Build the masked trainer of phases 2 and 3 from the LoRA trainer of the installed Stable Audio 3 MLX port.

Reads the port's scripts/lora_train_mlx.py (Stability AI, MIT licence; commit 790793b of
github.com/Stability-AI/stable-audio-3), applies six text edits and writes the result. The edits route the
per-batch inpainting conditioning and loss weights drawn by interlude_mask.py into the port's training step.
Every edit must match exactly once; otherwise the port has changed and the script stops.

    python make_masked_trainer.py <MLX port dir> <out file>
"""

import sys
from pathlib import Path

EDITS = [
    (
        "SCRIPTS_DIR = Path(__file__).resolve().parent\n",
        'import os\nSCRIPTS_DIR = Path(os.environ["SA3_SCRIPTS"]).resolve()\n'
        'sys.path.insert(0, os.environ["PAIR_MODEL_DIR"]); import interlude_mask  # noqa: E402\n',
    ),
    ("                seconds_in, drop_mask):\n", "                seconds_in, drop_mask, lac):\n"),
    (
        "                              local_add_cond=lac_const)\n",
        "                              local_add_cond=lac)\n",
    ),
    (
        "    value_and_grad = nn.value_and_grad(bundle, loss_fn)\n",
        "    value_and_grad = nn.value_and_grad(bundle, loss_fn)\n"
        '    _mask_rng = interlude_mask.new_rng(); _mask_phase = int(os.environ["INTERLUDE_MASK_PHASE"])\n',
    ),
    (
        "                   drop):\n        loss, grads = value_and_grad(bundle, latents, timesteps, loss_mask,\n"
        "                                     prompt_cond, seconds_in, drop)\n",
        "                   drop, lac):\n        loss, grads = value_and_grad(bundle, latents, timesteps, loss_mask,\n"
        "                                     prompt_cond, seconds_in, drop, lac)\n",
    ),
    (
        "                loss, grad_norm, lora_mag = train_step(\n"
        "                    latents, timesteps, loss_mask, prompt_cond, seconds_in, drop)\n",
        "                _lac, _weights = interlude_mask.draw(np.array(latents.astype(mx.float32)), _mask_rng, _mask_phase)\n"
        "                lac = mx.array(_lac).astype(mx.float16)\n"
        "                loss_mask = loss_mask.astype(mx.float32) * mx.array(_weights)\n"
        "                loss, grad_norm, lora_mag = train_step(\n"
        "                    latents, timesteps, loss_mask, prompt_cond, seconds_in, drop, lac)\n",
    ),
]


def make(port_dir, out_file):
    src = (Path(port_dir) / "scripts/lora_train_mlx.py").read_text()
    for old, new in EDITS:
        if src.count(old) != 1:
            raise SystemExit(
                f"the port's trainer has changed: expected exactly one occurrence of\n{old}"
            )
        src = src.replace(old, new)
    out_file = Path(out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(src)
    return out_file


if __name__ == "__main__":
    print(make(sys.argv[1], sys.argv[2]))
