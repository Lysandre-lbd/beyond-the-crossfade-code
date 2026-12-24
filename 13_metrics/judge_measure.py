"""Measure 8a: the precedence judge (see 01_judge) on every clip, window by window, on the CPU.

Every 8 s window on a 1 s grid, plus the exact starts asked for (zone edges), is encoded once, so that
    J(t) = judge score for "the 8 s after t follow the 8 s before t".
A score only means something compared with another score of the same judge.
  J_entry, J_arrival        J at the start and at the end of the zone;
  J_inside_min, _mean       J at the whole seconds of the zone at least 8 s from its edges (none for zones under 16 s);
  J_min_E, J_mean_E         J at the whole seconds of the whole clip;
  J_min_W8, J_mean_W8       J at the whole seconds of [arrival - 4, arrival + 4].
Codes are cached per audio file (md5) in --cache, never the audio.

    python judge_measure.py --clips <clips CSV> --out <measure folder> --judge-code <folder with score.py> --weights <judge checkpoint> --cache <folder>
"""

import argparse
import gc
import hashlib
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa

STEP_S, WINDOW_S = 1.0, 8.0
BATCH = 6
THREADS = 3


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class Judge:
    def __init__(self, code, weights, cache):
        import torch

        torch.set_num_threads(THREADS)
        self.torch = torch
        sys.path.insert(0, str(code))
        import score as SK

        self.SK = SK
        self.audio_judge = SK.JugeAudio(str(weights), appareil="cpu", retirer_voix=True)
        self.judge = self.audio_judge.juge
        with torch.no_grad():
            self.W = self.judge.W.detach().float().clone()
            self.scale = float(self.judge.log_echelle.exp().clamp(max=100))
        self.cache = Path(cache)
        self.cache.mkdir(parents=True, exist_ok=True)

    def mono_without_vocals(self, audio44):
        return self.audio_judge._mono_24k(self.audio_judge._sans_voix(audio44)).astype(np.float32)

    def encode(self, mono24, starts):
        """8 s windows starting at `starts` (s) -> X codes (n, 256), Y codes (n, 256), 2 s MERT summaries (n, 4, 768) float16."""
        sr = self.SK.SR_MERT
        n = int(WINDOW_S * sr)
        A, B, M = [], [], []
        with self.torch.no_grad():
            for i in range(0, len(starts), BATCH):
                pieces = []
                for t in starts[i : i + BATCH]:
                    k = int(round(t * sr))
                    x = mono24[k : k + n]
                    pieces.append(np.pad(x, (0, n - len(x))) if len(x) < n else x)
                # (l, 16, 768) in half precision, as in training
                v = self.audio_judge._encoder(pieces)
                A.append(self.judge.coder_x(v).float().numpy())
                B.append(self.judge.coder_y(v).float().numpy())
                M.append(v.float().reshape(v.shape[0], 4, 4, 768).mean(2).half().numpy())
        return np.concatenate(A), np.concatenate(B), np.concatenate(M)

    def score(self, a, b):
        a = self.torch.as_tensor(a, dtype=self.torch.float32)
        b = self.torch.as_tensor(b, dtype=self.torch.float32)
        return (self.scale * ((a @ self.W) * b).sum(-1)).numpy()

    def codes(self, path, extra=()):
        # Every 8 s window on a 1 s grid, plus the exact starts asked for; cached by the file's md5.
        f = self.cache / f"{md5(path)}.npz"
        if f.exists():
            z = np.load(f)
            d = {k: z[k] for k in z.files}
            if all(np.any(np.abs(d["debuts"] - t) < 1e-3) for t in extra):
                return d
        import librosa

        audio, _ = librosa.load(str(path), sr=self.SK.SR_DEMUCS, mono=False)
        if audio.ndim == 1:
            audio = np.stack([audio, audio])
        mono = self.mono_without_vocals(audio.astype(np.float32))
        duration = len(mono) / self.SK.SR_MERT
        starts = sorted(
            set(
                [round(x, 3) for x in np.arange(0, duration - WINDOW_S + 1e-6, STEP_S)]
                + [round(t, 3) for t in extra if 0 <= t <= duration - WINDOW_S + 1e-6]
            )
        )
        a, b, m = self.encode(mono, starts)
        d = dict(
            debuts=np.array(starts),
            a=a.astype(np.float16),
            b=b.astype(np.float16),
            m2=m,
            duree=np.array(duration),
        )
        np.savez(f, **d)
        return d

    def curve(self, d, junctions):
        """J(t) for each junction t (window starts matched within 1 ms; NaN when missing)."""
        starts = d["debuts"]
        out = np.full(len(junctions), np.nan)
        for i, t in enumerate(junctions):
            ix = np.flatnonzero(np.abs(starts - (t - WINDOW_S)) < 1e-3)
            iy = np.flatnonzero(np.abs(starts - t) < 1e-3)
            if len(ix) and len(iy):
                out[i] = float(
                    self.score(
                        d["a"][ix[:1]].astype(np.float32), d["b"][iy[:1]].astype(np.float32)
                    )[0]
                )
        return out


def summary(J, d, a, b, strict=False):
    """min and mean of J over the whole seconds of [a, b] (strict: at least 8 s from both edges)."""
    grid = np.arange(np.ceil(a), np.floor(b) + 1e-6, 1.0)
    if strict:
        grid = grid[(grid >= a + 8 - 1e-6) & (grid <= b - 8 + 1e-6)]
    values = J.curve(d, grid) if len(grid) else np.array([])
    values = values[np.isfinite(values)]
    return (float(values.min()), float(values.mean())) if len(values) else (None, None)


def measure(J, clip):
    zs, ze = clip["zone_start"], clip["zone_end"]
    d = J.codes(
        clip["file"], extra=[round(zs - 8, 3), round(zs, 3), round(ze - 8, 3), round(ze, 3)]
    )
    duration = float(d["duree"])
    v = dict(
        J_entry=float(J.curve(d, [round(zs, 3)])[0]), J_arrival=float(J.curve(d, [round(ze, 3)])[0])
    )
    v["J_inside_min"], v["J_inside_mean"] = summary(J, d, zs, ze, strict=True)
    v["J_min_E"], v["J_mean_E"] = summary(J, d, 8.0, duration - 8.0)
    v["J_min_W8"], v["J_mean_W8"] = summary(J, d, ze - C.HALF_W8, ze + C.HALF_W8)
    return v


def main():
    p = C.common_args(argparse.ArgumentParser(description=__doc__.splitlines()[0]))
    p.add_argument("--judge-code", required=True, help="folder holding the judge's score.py")
    p.add_argument("--weights", required=True, help="judge weights (checkpoint of 01_judge)")
    p.add_argument("--cache", required=True, help="folder for the per-file window codes")
    a = p.parse_args()
    J = Judge(a.judge_code, a.weights, a.cache)
    store = C.ResultsFile(a.out, "judge", dict(method=__doc__.strip()))
    n = 0
    for clip in C.selected(C.read_clips(a.clips), a):
        if store.done(clip["id"]) or (a.limit is not None and n >= a.limit):
            continue
        C.wait_for_memory(50)
        store.put(clip["id"], measure(J, clip))
        n += 1
        gc.collect()
        C.log("judge", clip["id"], n, journal=a.journal)


if __name__ == "__main__":
    main()
