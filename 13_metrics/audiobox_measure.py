"""Measure 2: Audiobox Aesthetics (facebookresearch/audiobox-aesthetics, weights `facebook/audiobox-aesthetics`).
Four axes per window: CE (content enjoyment), CU (content usefulness), PC (production complexity), PQ (production quality) -> ab_<axis>_<W>.
The package's own slicing is used: 10 s slices every 10 s, the last one zero-padded, mean weighted by the real length.
CPU, 2 threads. A window shorter than 0.5 s (a hard cut has a zone of 0 s) gets no value.

    python audiobox_measure.py --clips <clips CSV> --out <measure folder>     (environment with audiobox_aesthetics)
"""

import argparse
import gc
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa

SR = 16000  # Audiobox input rate
THREADS = 2
MIN_WINDOW_S = 0.5  # no value rather than a crash on a 0 s zone


def main():
    a = C.common_args(argparse.ArgumentParser(description=__doc__.splitlines()[0])).parse_args()
    import torch

    torch.set_num_threads(THREADS)
    # keep the GPU free: the package would pick it by default
    torch.backends.mps.is_available = lambda: False
    from audiobox_aesthetics.infer import initialize_predictor

    C.wait_for_memory(50)
    predictor = initialize_predictor()
    C.log("audiobox on", predictor.device, journal=a.journal)
    store = C.ResultsFile(a.out, "audiobox", dict(method=__doc__.strip()))
    n = 0
    for clip in C.selected(C.read_clips(a.clips), a):
        if store.done(clip["id"]) or (a.limit is not None and n >= a.limit):
            continue
        C.wait_for_memory(50)
        y = C.decode(clip["file"], SR)
        v = {}
        for w, (t0, t1) in C.windows(clip, len(y) / SR).items():
            if t1 - t0 < MIN_WINDOW_S:
                continue
            x = torch.tensor(C.cut(y, SR, t0, t1)).float().unsqueeze(0)
            r = predictor.forward([{"path": x, "sample_rate": SR}])[0]
            for axis, value in r.items():
                v[f"ab_{axis}_{w}"] = float(value)
        store.put(clip["id"], v)
        n += 1
        del y
        gc.collect()
        C.log("audiobox", clip["id"], n, journal=a.journal)


if __name__ == "__main__":
    main()
