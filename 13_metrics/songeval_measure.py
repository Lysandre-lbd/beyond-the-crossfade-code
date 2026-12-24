"""Measure 3a: SongEval (ASLP-lab/SongEval, weights ckpt/model.safetensors; encoder MuQ `OpenMuQ/MuQ-large-msd-iter`).
Their chain (eval.py) on each window: mono 24 kHz, MuQ, hidden layer 6, attention head -> five axes from 1 to 5,
se_<axis>_<W>: coherence, musicality, memorability, clarity, naturalness. CPU, 2 threads.

    python songeval_measure.py --clips <clips CSV> --out <measure folder> --songeval-code <SongEval clone>
"""

import argparse
import gc
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa

SR = 24000
HIDDEN_LAYER = 6
# order of their eval.py outputs
AXES = ("coherence", "musicality", "memorability", "clarity", "naturalness")
MUQ = "OpenMuQ/MuQ-large-msd-iter"
THREADS = 2


def main():
    p = C.common_args(argparse.ArgumentParser(description=__doc__.splitlines()[0]))
    p.add_argument(
        "--songeval-code",
        required=True,
        help="clone of github.com/ASLP-lab/SongEval (config.yaml, ckpt/model.safetensors)",
    )
    a = p.parse_args()
    import torch

    torch.set_num_threads(THREADS)
    code = Path(a.songeval_code)
    sys.path.insert(0, str(code))
    from hydra.utils import instantiate
    from muq import MuQ
    from omegaconf import OmegaConf
    from safetensors.torch import load_file

    C.wait_for_memory(50)
    head = instantiate(OmegaConf.load(code / "config.yaml").generator).eval()
    missing = head.load_state_dict(
        load_file(str(code / "ckpt/model.safetensors"), device="cpu"), strict=False
    )
    C.log(
        "songeval head loaded, missing keys",
        len(missing.missing_keys),
        "unexpected",
        len(missing.unexpected_keys),
        journal=a.journal,
    )
    muq = MuQ.from_pretrained(MUQ).eval()
    store = C.ResultsFile(a.out, "songeval", dict(method=__doc__.strip()))
    n = 0
    for clip in C.selected(C.read_clips(a.clips), a):
        if store.done(clip["id"]) or (a.limit is not None and n >= a.limit):
            continue
        C.wait_for_memory(50)
        y = C.decode(clip["file"], SR)
        v = {}
        for w, (t0, t1) in C.windows(clip, len(y) / SR).items():
            with torch.no_grad():
                h = muq(
                    torch.tensor(C.cut(y, SR, t0, t1)).float().unsqueeze(0),
                    output_hidden_states=True,
                )["hidden_states"][HIDDEN_LAYER]
                s = head(h).squeeze(0)
            for k, axis in enumerate(AXES):
                v[f"se_{axis}_{w}"] = float(s[k])
        store.put(clip["id"], v)
        n += 1
        del y
        gc.collect()
        C.log("songeval", clip["id"], n, journal=a.journal)


if __name__ == "__main__":
    main()
