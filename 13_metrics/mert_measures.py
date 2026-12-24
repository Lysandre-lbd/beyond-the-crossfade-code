"""Measures 1d and 1e: FAD and KAD with MERT-v1-95M frames against a reference set of songs.

  MERT frames  last layer of MERT-v1-95M, 75 frames per second, mono 24 kHz, the audio encoded in 10 s chunks (a last chunk under 1 s is dropped);
  fad_mert_<W> Frechet distance between the Gaussian of the window's frames and the reference Gaussian;
  kad_mert_<W> kernel distance (Chung et al., 2025): unbiased MMD^2, Gaussian kernel whose width is the median distance between reference frames,
               x1000; at most 800 frames drawn from the window, 3,000 from the reference (60 per reference file first), with a fixed seed.
No value when the window has 50 frames or fewer. The reference statistics are cached in the measure folder.
The KAD draws with one random generator per run, so a long window's value depends on the clips measured before it.

    python mert_measures.py --clips <clips CSV> --out <measure folder> --reference <folder of reference audio>
"""

import argparse
import gc
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa

# ---- settings
SR = 44100  # audio loaded at 44.1 kHz mono, then resampled
SR_MERT = 24000  # MERT input rate
CHUNK_S = 10.0  # each 10 s chunk encoded alone
MERT_MODEL = "m-a-p/MERT-v1-95M"
MIN_FRAMES = 50  # fewer frames: no value
KAD_SEED = 106  # one generator for the whole run
KAD_WINDOW_MAX, KAD_REF_MAX, KAD_PER_FILE = 800, 3000, 60
KAD_SCALE = 1000
# the kernel width is the median distance among the first 1,500 reference frames
WIDTH_FRAMES = 1500
AUDIO_EXT = (".mp3", ".wav", ".flac", ".m4a")
THREADS = 2

RNG = np.random.default_rng(KAD_SEED)


class Mert:
    """Frozen MERT-v1-95M: last-layer frames of an audio signal."""

    def __init__(self):
        import torch

        torch.set_num_threads(THREADS)
        self.torch = torch
        from transformers import AutoModel, Wav2Vec2FeatureExtractor

        C.wait_for_memory(45)
        self.prep = Wav2Vec2FeatureExtractor.from_pretrained(MERT_MODEL, trust_remote_code=True)
        self.mert = AutoModel.from_pretrained(MERT_MODEL, trust_remote_code=True).eval()
        import essentia

        essentia.log.warningActive = False
        import essentia.standard as es

        self.es = es

    def load(self, path):
        return self.es.MonoLoader(filename=str(path), sampleRate=SR)().astype(np.float32)

    def frames(self, y44):
        """(frame times, frames float32): last layer, 10 s chunks encoded alone."""
        import librosa

        y = librosa.resample(y44, orig_sr=SR, target_sr=SR_MERT).astype(np.float32)
        times, frames = [], []
        n = int(CHUNK_S * SR_MERT)
        for k in range(0, len(y), n):
            x = y[k : k + n]
            if len(x) < SR_MERT:  # under one second: dropped
                break
            with self.torch.no_grad():
                h = (
                    self.mert(**self.prep(x, sampling_rate=SR_MERT, return_tensors="pt"))
                    .last_hidden_state[0]
                    .numpy()
                )
            dt = len(x) / SR_MERT / h.shape[0]
            times.append(k / SR_MERT + (np.arange(h.shape[0]) + 0.5) * dt)
            frames.append(h.astype(np.float32))
        return np.concatenate(times), np.concatenate(frames)


def gaussian(X):
    X = X.astype(np.float64)
    return X.mean(0), np.cov(X, rowvar=False)


class Frechet:
    """Frechet distance to a fixed reference: |mu - mu_r|^2 + Tr(S) + Tr(S_r) - 2 Tr((S S_r)^1/2),
    with Tr((S S_r)^1/2) = sum sqrt(eig(S_r^1/2 S S_r^1/2)) (symmetric; same value as scipy sqrtm, stable when S is rank-deficient).
    """

    def __init__(self, mu_r, s_r):
        self.mu_r, self.s_r = mu_r, s_r
        w, v = np.linalg.eigh(s_r)
        self.root = (v * np.sqrt(np.clip(w, 0, None))) @ v.T
        self.trace_r = float(np.trace(s_r))

    def __call__(self, X):
        mu, s = gaussian(X)
        d = mu - self.mu_r
        lam = np.linalg.eigvalsh(self.root @ s @ self.root)
        return float(
            d.dot(d) + np.trace(s) + self.trace_r - 2 * np.sqrt(np.clip(lam, 0, None)).sum()
        )


def sq_dist(a, b):
    return np.maximum((a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2 * a @ b.T, 0.0)


class KAD:
    """Unbiased MMD^2 with a Gaussian kernel of median width, against fixed reference frames."""

    def __init__(self, Y):
        self.Y = Y.astype(np.float64)
        d = sq_dist(self.Y[:WIDTH_FRAMES], self.Y[:WIDTH_FRAMES])
        self.h2 = float(np.median(d[np.triu_indices(len(d), 1)]))
        k = np.exp(-sq_dist(self.Y, self.Y) / (2 * self.h2))
        n = len(k)
        self.kyy = (k.sum() - np.trace(k)) / (n * (n - 1))

    def __call__(self, X):
        X = X.astype(np.float64)
        if len(X) > KAD_WINDOW_MAX:
            X = X[RNG.choice(len(X), size=KAD_WINDOW_MAX, replace=False)]
        m = len(X)
        kxx = np.exp(-sq_dist(X, X) / (2 * self.h2))
        kxy = np.exp(-sq_dist(X, self.Y) / (2 * self.h2))
        return KAD_SCALE * float(
            (kxx.sum() - np.trace(kxx)) / (m * (m - 1)) + self.kyy - 2 * kxy.mean()
        )


def reference_files(folder):
    return sorted(f for f in Path(folder).rglob("*") if f.suffix.lower() in AUDIO_EXT)


def reference_gaussian(M, files, cache):
    # The reference Gaussian, accumulated file by file so that no more than one file of frames is in memory.
    if cache.exists():
        z = np.load(cache)
        return z["mu"], z["sigma"]
    s, ss, n = np.zeros(768), np.zeros((768, 768)), 0
    for i, f in enumerate(files):
        C.wait_for_memory(45)
        _, X = M.frames(M.load(f))
        X = X.astype(np.float64)
        s += X.sum(0)
        ss += X.T @ X
        n += len(X)
        if i % 10 == 0:
            C.log(f"reference {i + 1}/{len(files)}")
    mu = s / n
    sigma = (ss - n * np.outer(mu, mu)) / (n - 1)
    np.savez(cache, mu=mu, sigma=sigma, n=n, files=len(files))
    return mu, sigma


def reference_kad_frames(M, files, cache):
    # 60 frames per reference file, then 3,000 in all, drawn with the run's generator.
    if cache.exists():
        return np.load(cache)
    Y = []
    for f in files:
        C.wait_for_memory(45)
        _, X = M.frames(M.load(f))
        Y.append(X[RNG.choice(len(X), size=min(KAD_PER_FILE, len(X)), replace=False)])
    Y = np.concatenate(Y)
    Y = Y[RNG.choice(len(Y), size=min(KAD_REF_MAX, len(Y)), replace=False)].astype(np.float32)
    np.save(cache, Y)
    return Y


def main():
    p = C.common_args(argparse.ArgumentParser(description=__doc__.splitlines()[0]))
    p.add_argument(
        "--reference", default=None, help="folder of reference audio (needed once, then cached)"
    )
    p.add_argument(
        "--reference-gaussian",
        default=None,
        help="cached reference Gaussian (.npz with mu, sigma); default <out>/reference_mert_gaussian.npz",
    )
    p.add_argument(
        "--reference-kad",
        default=None,
        help="cached reference frames for the KAD (.npy); default <out>/reference_mert_kad.npy",
    )
    a = p.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    gauss_cache = Path(a.reference_gaussian or out / "reference_mert_gaussian.npz")
    kad_cache = Path(a.reference_kad or out / "reference_mert_kad.npy")
    files = reference_files(a.reference) if a.reference else []
    if (not gauss_cache.exists() or not kad_cache.exists()) and not files:
        raise SystemExit("no cached reference: give --reference <folder of reference audio>")
    store = C.ResultsFile(out, "mert", dict(method=__doc__.strip()))
    M = Mert()
    F = Frechet(*reference_gaussian(M, files, gauss_cache))
    K = KAD(reference_kad_frames(M, files, kad_cache))
    n = 0
    for clip in C.selected(C.read_clips(a.clips), a):
        if store.done(clip["id"]) or (a.limit is not None and n >= a.limit):
            continue
        C.wait_for_memory(45)
        y = M.load(clip["file"])
        T, X = M.frames(y)
        duration = len(y) / SR
        v = {}
        for w, (t0, t1) in C.windows(clip, duration).items():
            k = (T >= t0) & (T < t1)
            v[f"fad_mert_{w}"] = F(X[k]) if k.sum() > MIN_FRAMES else None
            v[f"kad_mert_{w}"] = K(X[k]) if k.sum() > MIN_FRAMES else None
        store.put(clip["id"], v)
        n += 1
        del y, X
        gc.collect()
        C.log("mert", clip["id"], n, journal=a.journal)


if __name__ == "__main__":
    main()
