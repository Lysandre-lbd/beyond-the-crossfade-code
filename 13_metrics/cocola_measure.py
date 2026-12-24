"""Measures 5a-5c: COCOLA (gladia-research-group/cocola; model COCOLA_HP_v1, link in their README).
COCOLA scores the coherence of two stems played together (5 s at 16 kHz); mode BOTH (the standard score).
  cocola_before_<W>   5 s before the window against its first 5 s (out of COCOLA's domain); not for E;
  cocola_after_<W>    last 5 s of the window against the 5 s after; not for E, nor when the clip ends first;
  cocola_drums_<W>    drums against the rest (bass + other + vocals), Demucs stems (demucs_stems.py), mean over 5 s slices every 2.5 s;
  cocola_vocals_<W>   vocals against the rest (drums + bass + other), likewise; cocola_<stem>_n_<W> = number of slices used.
A slice where the stem or the rest is under -50 dBFS (RMS) is skipped: COCOLA normalises each spectrum by its maximum and would
score separation noise.

    python cocola_measure.py --clips <clips CSV> --out <measure folder> --stems <stems folder> --cocola-code <cocola clone> --weights COCOLA_HP_v1.ckpt
"""

import argparse
import gc
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa
from demucs_stems import stem_file  # noqa

SR, N = 16000, 80000  # 5 s at 16 kHz
SPAN_S, STEP_S = 5.0, 2.5
SILENCE = 10 ** (-50 / 20)  # -50 dBFS RMS
BATCH = 8
THREADS = 2


def rms(x):
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if len(x) else 0.0


class Cocola:
    def __init__(self, code, weights, journal=None):
        import torch

        torch.set_num_threads(THREADS)
        self.torch = torch
        sys.path.insert(0, str(code))
        from contrastive_model import constants
        from contrastive_model.contrastive_model import CoCola
        from feature_extraction.feature_extraction import CoColaFeatureExtractor

        C.wait_for_memory(50)
        try:  # safe load: allow only the enums of COCOLA's constants file, the only classes the checkpoint holds besides weights
            import enum

            torch.serialization.add_safe_globals(
                [
                    c
                    for c in vars(constants).values()
                    if isinstance(c, type) and issubclass(c, enum.Enum) and c is not enum.Enum
                ]
            )
            model = CoCola.load_from_checkpoint(str(weights), map_location="cpu")
        except Exception as e:
            C.log("cocola: safe load refused", repr(e)[:200], journal=journal)
            load = torch.load
            torch.load = lambda *x, **k: load(*x, **{**k, "weights_only": False})
            model = CoCola.load_from_checkpoint(str(weights), map_location="cpu")
            torch.load = load
        model.eval()
        model.set_embedding_mode(constants.EmbeddingMode.BOTH)
        self.model, self.features = model, CoColaFeatureExtractor()

    def scores(self, pairs):
        """COCOLA score of each (x, y) pair of 5 s slices."""
        if not pairs:
            return []
        t = self.torch
        X = t.stack([t.tensor(x).float()[None] for x, _ in pairs])
        Y = t.stack([t.tensor(y).float()[None] for _, y in pairs])
        with t.no_grad():
            fx, fy = self.features(X), self.features(Y)
            if fx.dim() == 3:
                fx, fy = fx[None], fy[None]
            return self.model.score(fx, fy).reshape(-1).numpy().tolist()


def stem_against_rest(M, stem, rest, a, b):
    # Mean coherence of one stem with the rest of the mix, over 5 s slices that are not silent.
    pairs = []
    for t in np.arange(a, b - SPAN_S + 1e-6, STEP_S):
        s, r = C.cut(stem, SR, t, t + SPAN_S), C.cut(rest, SR, t, t + SPAN_S)
        if len(s) == N and rms(s) >= SILENCE and rms(r) >= SILENCE:
            pairs.append((s, r))
    scores = [x for k in range(0, len(pairs), BATCH) for x in M.scores(pairs[k : k + BATCH])]
    return (float(np.mean(scores)) if scores else None), len(scores)


def measure(M, clip, stems_folder):
    y = C.decode(clip["file"], SR)
    duration = len(y) / SR
    P = np.load(stem_file(stems_folder, clip["id"]))
    assert str(P["id"]) == clip["id"], (P["id"], clip["id"])
    S = {k: P[k].astype(np.float32)[: len(y)] for k in ("drums", "bass", "other", "vocals")}
    rest_of_drums = S["bass"] + S["other"] + S["vocals"]
    rest_of_vocals = S["drums"] + S["bass"] + S["other"]
    v = {}
    for w, (a, b) in C.windows(clip, duration).items():
        x0, x1 = C.cut(y, SR, a - SPAN_S, a), C.cut(y, SR, a, a + SPAN_S)
        v[f"cocola_before_{w}"] = (
            M.scores([(x0, x1)])[0] if a >= SPAN_S and len(x0) == N and len(x1) == N else None
        )
        x0, x1 = C.cut(y, SR, b - SPAN_S, b), C.cut(y, SR, b, b + SPAN_S)
        v[f"cocola_after_{w}"] = (
            M.scores([(x0, x1)])[0]
            if b + SPAN_S <= duration and len(x0) == N and len(x1) == N
            else None
        )
        for name, stem, rest in (
            ("drums", S["drums"], rest_of_drums),
            ("vocals", S["vocals"], rest_of_vocals),
        ):
            v[f"cocola_{name}_{w}"], v[f"cocola_{name}_n_{w}"] = stem_against_rest(
                M, stem, rest, a, b
            )
    return v


def main():
    p = C.common_args(argparse.ArgumentParser(description=__doc__.splitlines()[0]))
    p.add_argument("--stems", required=True, help="folder written by demucs_stems.py")
    p.add_argument(
        "--cocola-code", required=True, help="clone of github.com/gladia-research-group/cocola"
    )
    p.add_argument("--weights", required=True, help="COCOLA_HP_v1.ckpt")
    a = p.parse_args()
    M = Cocola(a.cocola_code, a.weights, a.journal)
    store = C.ResultsFile(a.out, "cocola", dict(method=__doc__.strip()))
    n = 0
    for clip in C.selected(C.read_clips(a.clips), a):
        if store.done(clip["id"]) or (a.limit is not None and n >= a.limit):
            continue
        C.wait_for_memory(50)
        store.put(clip["id"], measure(M, clip, a.stems))
        n += 1
        gc.collect()
        C.log("cocola", clip["id"], n, journal=a.journal)


if __name__ == "__main__":
    main()
