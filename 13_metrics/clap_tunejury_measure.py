"""Measures 1a-1c (CLAP) and 4 (TuneJury).
Encoders: LAION-CLAP music (`lukewys/laion_clap`, music_audioset_epoch_15_esc_90.14.pt) and MERT-v1-330M;
TuneJury head (`checkpoints/tunejury.pt`), code `yonghyunk1m/TuneJury`.
  clap_dist_<W>     1 - cosine between the window's mean CLAP embedding and the reference's mean embedding;
  kad_clap_<W>      unbiased MMD^2 (Gaussian kernel, median width of the reference, x1000) between the window's embeddings and the
                    reference's; 10 s slices every 2 s; one slice, padded by repetition, when the window is shorter than 10 s
                    (always W8); with one slice the x-x term is k(x,x) = 1 (biased form);
  clap_AZ, clap_ZB  cosine between the zone (mean of its slices) and the 10 s before it, and between the zone and the 10 s after it;
  tunejury_<W>      TuneJury score, empty prompt, following their release protocol (scripts/verify_release_scores.py): CLAP on the
                    middle 10 s of the window (repeated if shorter), MERT-330M on the whole window (mean of the last-layer frames).

    python clap_tunejury_measure.py --clips <clips CSV> --out <measure folder> --tunejury-code <TuneJury clone> [--reference <audio folder>]
"""

import argparse
import gc
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa

SR_CLAP, SR_MERT = 48000, 24000
SLICE_S, STEP_S = 10.0, 2.0
BATCH = 8
CONTEXT_S = 10.0  # clap_AZ / clap_ZB: 10 s before and after the zone
CLAP_CKPT = ("lukewys/laion_clap", "music_audioset_epoch_15_esc_90.14.pt")
MERT_330M = "m-a-p/MERT-v1-330M"
TUNEJURY_INPUT = 2048  # 512 CLAP + 1024 MERT-330M + 512 text
THREADS = 2
AUDIO_EXT = (".mp3", ".wav", ".flac", ".m4a")


class Encoders:
    def __init__(self, tunejury_code):
        import torch

        torch.set_num_threads(THREADS)
        self.torch = torch
        sys.path.insert(0, str(tunejury_code))
        import laion_clap
        from huggingface_hub import hf_hub_download
        from transformers import AutoModel, Wav2Vec2FeatureExtractor
        from tunejury.model import TuneJury

        C.wait_for_memory(50)
        self.clap = laion_clap.CLAP_Module(enable_fusion=False, amodel="HTSAT-base")
        self.clap.load_ckpt(ckpt=hf_hub_download(*CLAP_CKPT))
        self.clap.eval()
        self.prep = Wav2Vec2FeatureExtractor.from_pretrained(MERT_330M, trust_remote_code=True)
        self.mert = AutoModel.from_pretrained(MERT_330M, trust_remote_code=True).eval()
        self.head = TuneJury(input_dim=TUNEJURY_INPUT)
        weights = Path(tunejury_code) / "checkpoints/tunejury.pt"
        try:
            state = torch.load(str(weights), map_location="cpu", weights_only=True)
        except Exception as e:  # full load when the safe load refuses
            C.log("tunejury: safe load refused", repr(e)[:150])
            state = torch.load(str(weights), map_location="cpu", weights_only=False)
        self.head.load_state_dict(state if "state_dict" not in state else state["state_dict"])
        self.head.eval()

    def clap_slices(self, y48, length=SLICE_S, step=STEP_S):
        """normalised CLAP embeddings of `length` s slices every `step` s (at least one slice)."""
        n, h = int(length * SR_CLAP), int(step * SR_CLAP)
        starts = list(range(0, max(len(y48) - n, 0) + 1, h)) or [0]
        X = [y48[d : d + n] for d in starts]
        out = []
        with self.torch.no_grad():
            for i in range(0, len(X), BATCH):
                L = max(len(x) for x in X[i : i + BATCH])
                b = np.stack(
                    [np.pad(x, (0, L - len(x))) if len(x) < L else x for x in X[i : i + BATCH]]
                )
                out.append(
                    self.clap.get_audio_embedding_from_data(
                        x=b.astype(np.float32), use_tensor=False
                    )
                )
        E = np.concatenate(out)
        return E / np.linalg.norm(E, axis=1, keepdims=True)

    def mert_mean(self, y24):
        with self.torch.no_grad():
            h = self.mert(
                **self.prep(y24, sampling_rate=SR_MERT, return_tensors="pt")
            ).last_hidden_state[0]
        return h.mean(0).float()

    def tunejury(self, y48, y24):
        n = int(SLICE_S * SR_CLAP)
        if len(y48) > n:
            d = (len(y48) - n) // 2
            y48 = y48[d : d + n]
        with self.torch.no_grad():
            c = self.clap.get_audio_embedding_from_data(
                x=y48[None, :].astype(np.float32), use_tensor=False
            )[0]
            f = self.torch.cat(
                [
                    self.torch.tensor(c, dtype=self.torch.float32),
                    self.mert_mean(y24),
                    self.torch.zeros(512),
                ]
            ).unsqueeze(0)
            return float(self.head(f).item())


def mmd(X, Y, h2, kyy):
    def d2(a, b):
        return np.maximum((a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2 * a @ b.T, 0)

    m = len(X)
    kxx = np.exp(-d2(X, X) / (2 * h2))
    kxy = np.exp(-d2(X, Y) / (2 * h2))
    xx = (kxx.sum() - np.trace(kxx)) / (m * (m - 1)) if m >= 2 else 1.0
    return 1000 * float(xx + kyy - 2 * kxy.mean())


def reference_embeddings(M, folder, cache):
    if cache.exists():
        return np.load(cache)
    files = sorted(f for f in Path(folder).rglob("*") if f.suffix.lower() in AUDIO_EXT)
    Y = []
    for i, f in enumerate(files):
        C.wait_for_memory(50)
        Y.append(M.clap_slices(C.decode(f, SR_CLAP)))
        if i % 10 == 0:
            C.log(f"CLAP reference {i + 1}")
    Y = np.concatenate(Y).astype(np.float32)
    np.save(cache, Y)
    return Y


def reference_stats(Y):
    Y = Y.astype(np.float64)
    centre = Y.mean(0)
    centre /= np.linalg.norm(centre)
    d = np.maximum((Y * Y).sum(1)[:, None] + (Y * Y).sum(1)[None, :] - 2 * Y @ Y.T, 0)
    h2 = float(np.median(d[np.triu_indices(len(d), 1)]))
    k = np.exp(-d / (2 * h2))
    kyy = (k.sum() - np.trace(k)) / (len(k) * (len(k) - 1))
    return Y, centre, h2, kyy


def unit_mean(E):
    m = E.mean(0)
    return m / np.linalg.norm(m)


def measure(M, clip, Y, centre, h2, kyy):
    """Every value of one clip. M: the Encoders; Y, centre, h2, kyy: the reference embeddings, their unit mean,
    the squared kernel width and the reference-reference kernel term (reference_stats)."""
    y48, y24 = C.decode(clip["file"], SR_CLAP), C.decode(clip["file"], SR_MERT)
    duration = len(y48) / SR_CLAP
    zone = unit_mean(M.clap_slices(C.cut(y48, SR_CLAP, clip["zone_start"], clip["zone_end"])))
    v = {}
    for w, (a, b) in C.windows(clip, duration).items():
        Fw = M.clap_slices(C.cut(y48, SR_CLAP, a, b))
        v[f"clap_dist_{w}"] = float(1 - unit_mean(Fw) @ centre)
        v[f"kad_clap_{w}"] = mmd(Fw.astype(np.float64), Y, h2, kyy)
        v[f"tunejury_{w}"] = M.tunejury(C.cut(y48, SR_CLAP, a, b), C.cut(y24, SR_MERT, a, b))
    # Does the zone sound like what comes just before it (A) and just after it (B)?
    for name, (a, b) in (
        ("clap_AZ", (max(0, clip["zone_start"] - CONTEXT_S), clip["zone_start"])),
        ("clap_ZB", (clip["zone_end"], min(duration, clip["zone_end"] + CONTEXT_S))),
    ):
        v[name] = float(unit_mean(M.clap_slices(C.cut(y48, SR_CLAP, a, b))) @ zone)
    return v


def main():
    p = C.common_args(argparse.ArgumentParser(description=__doc__.splitlines()[0]))
    p.add_argument(
        "--tunejury-code",
        required=True,
        help="clone of github.com/yonghyunk1m/TuneJury (with checkpoints/tunejury.pt)",
    )
    p.add_argument(
        "--reference", default=None, help="folder of reference audio (needed once, then cached)"
    )
    p.add_argument(
        "--reference-cache",
        default=None,
        help="cached CLAP reference embeddings (.npy); default <out>/reference_clap.npy",
    )
    a = p.parse_args()
    cache = Path(a.reference_cache or Path(a.out) / "reference_clap.npy")
    if not cache.exists() and not a.reference:
        raise SystemExit("no cached reference: give --reference <folder of reference audio>")
    store = C.ResultsFile(a.out, "clap_tunejury", dict(method=__doc__.strip()))
    M = Encoders(a.tunejury_code)
    Y, centre, h2, kyy = reference_stats(reference_embeddings(M, a.reference, cache))
    n = 0
    for clip in C.selected(C.read_clips(a.clips), a):
        if store.done(clip["id"]) or (a.limit is not None and n >= a.limit):
            continue
        C.wait_for_memory(50)
        store.put(clip["id"], measure(M, clip, Y, centre, h2, kyy))
        n += 1
        gc.collect()
        C.log("clap_tunejury", clip["id"], n, journal=a.journal)


if __name__ == "__main__":
    main()
