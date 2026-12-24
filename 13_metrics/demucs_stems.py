"""Preparation for measure 5c: Demucs stems (htdemucs) of every clip, on the CPU.
Each clip is separated whole (stereo 44.1 kHz, shifts=1, overlap 0.25), then each stem is brought to mono 16 kHz (COCOLA's rate)
and stored as float16 in <stems folder>/<clip id with '/' -> '__'>.npz. With shifts=1 two runs give slightly different stems.

    HF_HUB_OFFLINE=1 python demucs_stems.py --clips <clips CSV> --stems <folder for stems>
"""

import argparse
import gc
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa

SR_IN, SR_OUT = 44100, 16000
SHIFTS, OVERLAP = 1, 0.25
THREADS = 3


def stem_file(folder, cid):
    return Path(folder) / (cid.replace("/", "__") + ".npz")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--clips", required=True)
    p.add_argument("--stems", required=True)
    p.add_argument("--only", nargs="*", default=None)
    p.add_argument("--journal", default=None)
    a = p.parse_args()
    import torch
    import torchaudio

    torch.set_num_threads(THREADS)
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    Path(a.stems).mkdir(parents=True, exist_ok=True)
    C.wait_for_memory(50)
    model = get_model("htdemucs").cpu().eval()
    for clip in C.selected(C.read_clips(a.clips), a):
        out_file = stem_file(a.stems, clip["id"])
        if out_file.exists():
            continue
        C.wait_for_memory(50)
        y = C.decode(clip["file"], SR_IN, mono=False)
        with torch.no_grad():
            s = apply_model(
                model,
                torch.from_numpy(y.T.copy())[None],
                shifts=SHIFTS,
                split=True,
                overlap=OVERLAP,
                progress=False,
            )[0]
            s = torchaudio.functional.resample(s.mean(1), SR_IN, SR_OUT).numpy()
        np.savez(
            out_file,
            id=clip["id"],
            **{name: s[k].astype(np.float16) for k, name in enumerate(model.sources)}
        )
        del y, s
        gc.collect()
        C.log("demucs", clip["id"], journal=a.journal)


if __name__ == "__main__":
    main()
