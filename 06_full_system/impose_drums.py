"""Called by generate.py at denoising steps 2, 4 and 6 (main environment, Demucs on CPU): between start_s and end_s, the
drums of the clean estimate are replaced by the skeleton's real drums:  y' = y − drums(y) + skeleton drums.

    python impose_drums.py <estimate.wav> <skeleton drums.wav (same scale, same origin)> <out.wav> <start_s> <end_s>
"""

import sys
import warnings

import numpy as np
import soundfile as sf

MARGIN_S = 1.0  # context on each side for Demucs
EDGE_S = 0.05  # edges of the swap


def main(fi, fb, fo, t0, t1):
    """fi: the estimate; fb: the skeleton's drums; fo: the file written; t0, t1: start and end of the swap (s)."""
    warnings.filterwarnings("ignore")
    import torch, demucs.api

    torch.set_num_threads(4)
    y, sr = sf.read(fi, dtype="float32", always_2d=True)
    drums_skeleton, _ = sf.read(fb, dtype="float32", always_2d=True)
    i0, i1 = max(0, int(t0 * sr)), min(len(y), int(t1 * sr))
    m0, m1 = max(0, i0 - int(MARGIN_S * sr)), min(len(y), i1 + int(MARGIN_S * sr))
    sep = demucs.api.Separator(model="htdemucs", device="cpu", shifts=1, overlap=0.25)
    _, st = sep.separate_tensor(torch.from_numpy(y[m0:m1].T.copy()), sr)
    d = st["drums"].numpy().T
    w = np.zeros(len(y), np.float32)
    w[i0:i1] = 1
    k = int(EDGE_S * sr)
    w = np.convolve(w, np.ones(k) / k, "same").astype(np.float32)[:, None]
    dr = np.zeros_like(y)
    dr[m0:m1] = d[: m1 - m0]
    br = np.zeros_like(y)
    L = min(len(drums_skeleton), len(y))
    br[:L] = drums_skeleton[:L]
    sf.write(fo, np.clip(y - w * dr + w * br, -1, 1), sr, subtype="FLOAT")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), float(sys.argv[5]))
