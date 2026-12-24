"""Measure 3b: MuQ-Eval A1 (dgtql/MuQ-Eval; weights `zhudi2825/MuQ-Eval-A1`; encoder MuQ `OpenMuQ/MuQ-large-msd-iter`).
Frozen MuQ, attention pooling, small head, score "MI" (musical impression, 1 to 5) -> muqeval_MI_<W>. CPU, 2 threads.
The model reads 10 s at 24 kHz (zero-padded when shorter). So that E and Z are read whole, we take the mean of the scores of
10 s slices every 5 s (the last one aligned on the end); one padded slice for W8.
The published config.yaml inherits from base.yaml: both are merged (base first), as their training does.

    python muqeval_measure.py --clips <clips CSV> --out <measure folder> --muqeval-code <MuQ-Eval clone>
"""

import argparse
import gc
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa

SR = 24000
SLICE, STEP = 240000, 120000  # 10 s slices every 5 s, at 24 kHz
BATCH = 4
WEIGHTS_REPO = "zhudi2825/MuQ-Eval-A1"
THREADS = 2


def slices(x, n, h):
    if len(x) <= n:
        return [x]
    d = list(range(0, len(x) - n + 1, h))
    if d[-1] != len(x) - n:
        d.append(len(x) - n)
    return [x[i : i + n] for i in d]


def load_model(code, journal):
    import torch

    sys.path.insert(0, str(code))
    from huggingface_hub import hf_hub_download
    from omegaconf import OmegaConf
    from src.model import MusicQualityModel

    cfg = OmegaConf.merge(
        OmegaConf.load(hf_hub_download(WEIGHTS_REPO, "base.yaml")),
        OmegaConf.load(hf_hub_download(WEIGHTS_REPO, "config.yaml")),
    )
    cfg.pop("defaults", None)
    model = MusicQualityModel(cfg)
    f = hf_hub_download(WEIGHTS_REPO, "model_state_dict.pt")
    try:
        state = torch.load(f, map_location="cpu", weights_only=True)
    except Exception as e:  # full load when the safe load refuses
        C.log("muqeval: safe load refused", repr(e)[:150], journal=journal)
        state = torch.load(f, map_location="cpu", weights_only=False)
    r = model.load_state_dict(state, strict=False)
    model.eval()
    C.log(
        "muqeval loaded, missing keys",
        len(r.missing_keys),
        r.missing_keys[:5],
        "unexpected",
        len(r.unexpected_keys),
        r.unexpected_keys[:5],
        journal=journal,
    )
    return model


def main():
    p = C.common_args(argparse.ArgumentParser(description=__doc__.splitlines()[0]))
    p.add_argument("--muqeval-code", required=True, help="clone of github.com/dgtql/MuQ-Eval")
    a = p.parse_args()
    import torch

    torch.set_num_threads(THREADS)
    C.wait_for_memory(50)
    model = load_model(a.muqeval_code, a.journal)
    store = C.ResultsFile(a.out, "muqeval", dict(method=__doc__.strip()))
    n = 0
    for clip in C.selected(C.read_clips(a.clips), a):
        if store.done(clip["id"]) or (a.limit is not None and n >= a.limit):
            continue
        C.wait_for_memory(50)
        y = C.decode(clip["file"], SR)
        v = {}
        for w, (t0, t1) in C.windows(clip, len(y) / SR).items():
            X = slices(C.cut(y, SR, t0, t1), SLICE, STEP)
            X = torch.stack(
                [torch.nn.functional.pad(torch.tensor(x).float(), (0, SLICE - len(x))) for x in X]
            )
            with torch.no_grad():
                s = np.concatenate(
                    [
                        model(X[i : i + BATCH])["MI"].reshape(-1).numpy()
                        for i in range(0, len(X), BATCH)
                    ]
                )
            v[f"muqeval_MI_{w}"] = float(np.mean(s))
        store.put(clip["id"], v)
        n += 1
        del y
        gc.collect()
        C.log("muqeval", clip["id"], n, journal=a.journal)


if __name__ == "__main__":
    main()
