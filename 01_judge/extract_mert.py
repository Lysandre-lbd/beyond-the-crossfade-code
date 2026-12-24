"""Step 3 of the judge: turn each vocal-free preview into frozen MERT vectors.

Output, one file per preview:
    <out>/windows/<id>.npz   emb (n, 16, 768) float16, debuts_s (n,)   each 8 s window encoded ALONE
    <out>/whole/<id>.npz     emb (m, 768) float16, debut_s ()          the whole span encoded at once (leak control)
    <out>/shifted/<id>.npz   emb (k, 16, 768) float16, debuts_s (k,)   windows starting 0.5 s and 1 s after each cut
                                                                       (splice control)

Usage:
    python extract_mert.py --vocal-free ../work/judge/vocal_free --out ../work/judge/mert [--device mps]
"""
import argparse
import math
import os
from pathlib import Path

import librosa
import numpy as np
import torch

# ---- settings
MERT_NAME = "m-a-p/MERT-v1-95M"   # the frozen music model
MERT_RATE = 24000                 # MERT-v1 reads mono 24 kHz
MERT_LAYERS = 12                  # the 12 transformer layers are averaged
WINDOW_S = 8.0                    # length of one window
VECTORS_PER_WINDOW = 16           # one vector per half second
GRID_FIRST_START_S = 1.0          # window starts 1, 3, ..., 19 s
GRID_STEP_S = 2.0
END_MARGIN_S = 1.0                # a window ends at least 1 s before the end of the preview
WHOLE_STEP_S = 0.5                # whole-clip control: one vector per half second
SPLICE_GAPS_S = (0.5, 1.0)        # test 2 redone with 0.5 s and 1 s of the song skipped between X and Y


def load_mert(device):
    """Frozen MERT and its 12 hooked layers. Recent `transformers` returns hidden_states=None for
    MERT's remote code, so the layers are captured with forward hooks."""
    from transformers import AutoModel, Wav2Vec2FeatureExtractor
    preprocessor = Wav2Vec2FeatureExtractor.from_pretrained(MERT_NAME, trust_remote_code=True)
    model = AutoModel.from_pretrained(MERT_NAME, trust_remote_code=True).to(device).eval()
    captured = []
    assert len(model.encoder.layers) == MERT_LAYERS
    for layer in model.encoder.layers:
        layer.register_forward_hook(lambda module, inputs, output: captured.append(
            output[0] if isinstance(output, tuple) else output))
    return preprocessor, model, captured


@torch.no_grad()
def mean_of_layers(mert, clips, device):
    """MERT frames (batch, frames, 768), averaged over the 12 layers."""
    preprocessor, model, captured = mert
    captured.clear()
    inputs = preprocessor(clips, sampling_rate=MERT_RATE, return_tensors="pt").to(device)
    model(**inputs)
    assert len(captured) == MERT_LAYERS
    hidden = torch.stack(captured).mean(0)
    captured.clear()
    return hidden


def pool_into_bins(hidden, n_bins):
    """Split the frame axis into n_bins nearly equal parts and average each one."""
    frames = hidden.shape[1]
    bounds = [round(k * frames / n_bins) for k in range(n_bins + 1)]
    return torch.stack([hidden[:, bounds[k]:bounds[k + 1]].mean(1) for k in range(n_bins)], dim=1)


def encode_windows_alone(mert, windows, device):
    """Each 8 s window goes through MERT on its own, so that X never sees Y (the leak)."""
    return pool_into_bins(mean_of_layers(mert, windows, device), VECTORS_PER_WINDOW).half()


def window_starts(duration_s):
    """1, 3, 5, ... s while the window ends at least 1 s before the end of the preview."""
    starts, start = [], GRID_FIRST_START_S
    while start + WINDOW_S <= duration_s - END_MARGIN_S + 1e-9:
        starts.append(start)
        start += GRID_STEP_S
    return np.array(starts, dtype=np.float32)


def whole_span_vectors(duration_s):
    """Number of half-second vectors of the whole-clip control: the span [1 s, duration - 1 s)
    (54 at 29.02 s, 55 at 29.78-29.99 s, 56 at 30.01 s, 57 at 30.69 s)."""
    return int(math.floor((duration_s - 2 * END_MARGIN_S) / WHOLE_STEP_S + 1e-9))


def encode_whole_span(mert, signal, device):
    """Leak control: the span is encoded at once, then cut into half seconds. Every vector then
    'hears' its neighbours, including the other side of any cut."""
    n_vectors = whole_span_vectors(len(signal) / MERT_RATE)
    start = int(GRID_FIRST_START_S * MERT_RATE)
    span = signal[start:start + int(n_vectors * WHOLE_STEP_S * MERT_RATE)]
    return pool_into_bins(mean_of_layers(mert, [span], device), n_vectors)[0].half()


def cut_times(starts):
    """A cut t has X = [t - 8, t] and Y = [t, t + 8] on the grid: t = 9, 11, ..."""
    return [float(s) for s in starts if s - WINDOW_S >= GRID_FIRST_START_S - 1e-9]


def shifted_starts(starts, duration_s):
    """Y windows that start 0.5 s or 1 s after each cut, kept when they end 1 s before the preview ends.
    Gives 6 cuts per song (9 to 19 s)."""
    shifted = [t + gap for t in cut_times(starts) for gap in SPLICE_GAPS_S]
    return np.array([s for s in shifted if s + WINDOW_S <= duration_s - END_MARGIN_S + 1e-9], dtype=np.float32)


def read_mono_24k(path):
    """Vocal-free preview as mono 24 kHz (librosa: mean of channels, then resampling)."""
    signal, _ = librosa.load(path, sr=MERT_RATE, mono=True)
    return signal


def cut_windows(signal, starts):
    size = int(WINDOW_S * MERT_RATE)
    return [signal[int(round(s * MERT_RATE)):int(round(s * MERT_RATE)) + size] for s in starts]


def encode_preview(mert, path, device, with_whole=True, with_shifted=True):
    signal = read_mono_24k(path)
    duration = len(signal) / MERT_RATE
    starts = window_starts(duration)
    result = {"windows": encode_windows_alone(mert, cut_windows(signal, starts), device).cpu().numpy(),
              "starts": starts}
    if with_whole:
        result["whole"] = encode_whole_span(mert, signal, device).cpu().numpy()
    if with_shifted:
        result["shifted_starts"] = shifted_starts(starts, duration)
        result["shifted"] = encode_windows_alone(mert, cut_windows(signal, result["shifted_starts"]),
                                                 device).cpu().numpy()
    return result


def save_preview(result, out_dir, preview_id):
    (out_dir / "windows").mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / "windows" / f"{preview_id}.npz", emb=result["windows"], debuts_s=result["starts"])
    if "whole" in result:
        (out_dir / "whole").mkdir(parents=True, exist_ok=True)
        np.savez(out_dir / "whole" / f"{preview_id}.npz", emb=result["whole"],
                 debut_s=np.float32(GRID_FIRST_START_S))
    if "shifted" in result:
        (out_dir / "shifted").mkdir(parents=True, exist_ok=True)
        np.savez(out_dir / "shifted" / f"{preview_id}.npz", emb=result["shifted"], debuts_s=result["shifted_starts"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--vocal-free", type=Path, required=True, help="folder of <id>.ogg written by remove_vocals.py")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--no-whole", action="store_true", help="skip the whole-clip leak control")
    parser.add_argument("--no-shifted", action="store_true", help="skip the splice-control windows")
    args = parser.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    mert = load_mert(args.device)
    for path in sorted(args.vocal_free.glob("[!.]*.ogg")):
        if (args.out / "windows" / f"{path.stem}.npz").exists():
            continue                                    # resume: a preview already encoded is kept
        result = encode_preview(mert, path, args.device, not args.no_whole, not args.no_shifted)
        save_preview(result, args.out, path.stem)
        print(path.stem, flush=True)


if __name__ == "__main__":
    main()
