"""The precedence judge (01_judge) applied along a whole render, window by window.

J(t) is the judge's score at junction t: X = the 8 s before t, Y = the 8 s after t. Higher = Y follows X better.
Every 8 s window is encoded once, on a 1 s grid plus a few exact starts (zone edges), and only its two 256-d codes are
kept (a = code_x, b = code_y). Then J(t) = scale · (a(t − 8) · W) · b(t), exactly the judge's score for (X, Y).

Scoring cached codes (JunctionScorer) needs only the judge's weights and torch: no Demucs, no MERT.
"""

import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[0]

# ---- settings
WINDOW_S = 8.0
GRID_S = 1.0  # one window start per second
MERT_SR = 24000  # MERT input rate
DEMUCS_SR = 44100  # Demucs input rate
BATCH = 6  # windows encoded together
THREADS = 3  # CPU threads
MATCH_S = 1e-3  # tolerance when looking up a window start


class JunctionScorer:
    """Scores junctions from cached window codes."""

    def __init__(self, weights_path):
        saved = torch.load(weights_path, map_location="cpu")
        state = saved["etat"]  # state dict of the judge (01_judge format)
        self.W = state["W"].detach().float().clone()
        self.scale = float(state["log_echelle"].exp().clamp(max=100))

    def score(self, a, b):
        """scale · (a · W) · b, row by row."""
        a = torch.as_tensor(np.asarray(a), dtype=torch.float32)
        b = torch.as_tensor(np.asarray(b), dtype=torch.float32)
        return (self.scale * ((a @ self.W) * b).sum(-1)).numpy()

    def curve(self, codes, junctions):
        """J(t) for each junction t; NaN when one of the two windows was not encoded."""
        starts = codes["debuts"]
        out = np.full(len(junctions), np.nan)
        for i, t in enumerate(junctions):
            ix = np.flatnonzero(np.abs(starts - (t - WINDOW_S)) < MATCH_S)
            iy = np.flatnonzero(np.abs(starts - t) < MATCH_S)
            if len(ix) and len(iy):
                out[i] = float(
                    self.score(
                        codes["a"][ix[:1]].astype(np.float32), codes["b"][iy[:1]].astype(np.float32)
                    )[0]
                )
        return out


def load_codes(cache_dir, key):
    f = Path(cache_dir) / f"{key}.npz"
    if not f.exists():
        return None
    z = np.load(f)
    return {k: z[k] for k in z.files}


class WindowEncoder:
    """Encodes every 8 s window of a render with the judge chain of 01_judge, and caches the codes."""

    def __init__(self, weights_path, cache_dir):
        sys.path.insert(0, str(ROOT / "01_judge"))
        import extract_mert, judge_model, remove_vocals  # 01_judge: the judge's own audio chain

        torch.set_num_threads(THREADS)
        self.em, self.rv = extract_mert, remove_vocals
        self.judge, _ = judge_model.load_judge(weights_path, "cpu")
        self.mert = extract_mert.load_mert("cpu")
        self.demucs = None
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def remove_vocals(self, stereo):
        """Demucs htdemucs on the whole sound, drums + bass + other kept."""
        if self.demucs is None:
            self.demucs = self.rv.load_demucs("cpu")
        return self.rv.without_vocals(self.demucs, stereo, "cpu")

    def mono_24k(self, stereo):
        """Peak brought under 0.99 if needed, then mono 24 kHz."""
        import librosa

        stereo, _ = self.rv.limit_peak(stereo)
        return librosa.resample(stereo.mean(0), orig_sr=DEMUCS_SR, target_sr=MERT_SR)

    @torch.no_grad()
    def encode(self, mono24, starts):
        """Windows starting at `starts` (s) -> a (n, 256), b (n, 256), m2 (n, 4, 768) float16."""
        n = int(WINDOW_S * MERT_SR)
        A, B, M = [], [], []
        for i in range(0, len(starts), BATCH):
            pieces = []
            for t in starts[i : i + BATCH]:
                k = int(round(t * MERT_SR))
                x = mono24[k : k + n]
                pieces.append(np.pad(x, (0, n - len(x))) if len(x) < n else x)
            # (l, 16, 768) in half precision, as in training
            v = self.em.encode_windows_alone(self.mert, pieces, "cpu")
            A.append(self.judge.encode_before(v).float().numpy())
            B.append(self.judge.encode_after(v).float().numpy())
            M.append(v.float().reshape(v.shape[0], 4, 4, 768).mean(2).half().numpy())
        return np.concatenate(A), np.concatenate(B), np.concatenate(M)

    def render(self, path, key, extra=(), remove_vocals=True):
        """All 8 s windows on the 1 s grid plus the `extra` starts; cached by key."""
        cached = load_codes(self.cache_dir, key)
        if cached is not None and not [
            t for t in extra if not np.any(np.abs(cached["debuts"] - t) < MATCH_S)
        ]:
            return cached
        import librosa

        stereo, _ = librosa.load(str(path), sr=DEMUCS_SR, mono=False)
        if stereo.ndim == 1:
            stereo = np.stack([stereo, stereo])
        stereo = stereo.astype(np.float32)
        if remove_vocals:
            stereo = self.remove_vocals(stereo)
        mono = self.mono_24k(stereo).astype(np.float32)
        dur = len(mono) / MERT_SR
        grid = [round(x, 3) for x in np.arange(0, dur - WINDOW_S + 1e-6, GRID_S)]
        starts = sorted(set(grid + [round(t, 3) for t in extra if 0 <= t <= dur - WINDOW_S + 1e-6]))
        a, b, m = self.encode(mono, starts)
        d = dict(
            debuts=np.array(starts),
            a=a.astype(np.float16),
            b=b.astype(np.float16),
            m2=m,
            duree=np.array(dur),
        )
        np.savez(self.cache_dir / f"{key}.npz", **d)
        return d
