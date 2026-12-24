"""Step 1 of the judge: remove the vocals from every 30 s preview with Demucs.

The interludes the judge scores have no vocals, so it is trained without them.

Usage:
    python remove_vocals.py --previews <folder of <id>.mp3> --out ../work/judge/vocal_free [--device mps]
Writes <out>/<id>.ogg and <out>/levels.csv (id, levels, peak, flagged_quiet).
"""
import argparse
import csv
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

# ---- settings
DEMUCS_MODEL = "htdemucs"
DEMUCS_RATE = 44100             # the rate htdemucs works at
DEMUCS_SHIFTS = 1               # one random time shift, so two runs differ slightly
DEMUCS_OVERLAP = 0.25
PEAK_LIMIT = 0.99               # a sum of stems whose peak is above this is scaled down to it
OGG_VORBIS_QUALITY = 0.6        # OGG Vorbis quality 6; libsndfile sets quality = 1 - compression_level
QUIET_MARGIN_DB = 20.0          # previews more than 20 dB under the median are listened to one by one


def load_demucs(device):
    from demucs.pretrained import get_model
    model = get_model(DEMUCS_MODEL).to(device).eval()
    assert model.samplerate == DEMUCS_RATE
    return model


def read_stereo_44k(path):
    """Preview as float32 stereo at 44.1 kHz, shape (2, samples)."""
    signal, _ = librosa.load(path, sr=DEMUCS_RATE, mono=False)
    if signal.ndim == 1:
        signal = np.stack([signal, signal])
    return signal.astype(np.float32)


@torch.no_grad()
def without_vocals(model, stereo, device):
    """Drums + bass + other, in the scale of the input. Demucs expects a normalised input (as in its own CLI)."""
    from demucs.apply import apply_model
    x = torch.from_numpy(stereo).to(device)
    reference = x.mean(0)
    mean, std = reference.mean(), reference.std()
    sources = apply_model(model, ((x - mean) / std)[None], device=device, shifts=DEMUCS_SHIFTS,
                          split=True, overlap=DEMUCS_OVERLAP, progress=False)[0]
    sources = sources * std + mean
    vocals = model.sources.index("vocals")
    return sum(sources[i] for i in range(len(model.sources)) if i != vocals).cpu().numpy()


def limit_peak(stereo):
    """Adding the stems can exceed full scale; scale down rather than clip."""
    peak = float(np.abs(stereo).max())
    return (stereo * (PEAK_LIMIT / peak) if peak > PEAK_LIMIT else stereo), peak


def level_dbfs(stereo):
    """RMS level over both channels, in dBFS."""
    rms = float(np.sqrt(np.mean(stereo ** 2)))
    return 20 * np.log10(max(rms, 1e-10))


def write_ogg(path, stereo):
    sf.write(path, stereo.T, DEMUCS_RATE, format="OGG", subtype="VORBIS",
             compression_level=1.0 - OGG_VORBIS_QUALITY)


LEVEL_COLUMNS = ["id", "duration_s", "level_original_db", "level_vocal_free_db", "peak_before_limit"]


def flag_quiet(levels_csv):
    """Mark previews far under the median level. A person listens to them and decides."""
    with open(levels_csv, newline="") as handle:
        rows = list(csv.DictReader(handle))
    median = float(np.median([float(row["level_vocal_free_db"]) for row in rows]))
    for row in rows:
        row["flagged_quiet"] = float(row["level_vocal_free_db"]) < median - QUIET_MARGIN_DB
    with open(levels_csv, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=LEVEL_COLUMNS + ["flagged_quiet"])
        writer.writeheader()
        writer.writerows(rows)


def measure_and_write(model, path, out, device):
    original = read_stereo_44k(path)
    summed = without_vocals(model, original, device)
    vocal_free, peak = limit_peak(summed)
    write_ogg(out / f"{path.stem}.ogg", vocal_free)
    return {"id": path.stem, "duration_s": round(original.shape[1] / DEMUCS_RATE, 2),
            "level_original_db": round(level_dbfs(original), 2),
            "level_vocal_free_db": round(level_dbfs(summed), 2), "peak_before_limit": round(peak, 3)}


def process_folder(previews, out, device):
    """One preview at a time; a preview already written is skipped, so a stopped run can resume."""
    out.mkdir(parents=True, exist_ok=True)
    levels_csv = out / "levels.csv"
    model = load_demucs(device)
    for path in sorted(previews.glob("[!.]*.mp3")):
        if (out / f"{path.stem}.ogg").exists():
            continue
        row = measure_and_write(model, path, out, device)
        new_file = not levels_csv.exists()
        with open(levels_csv, "a", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=LEVEL_COLUMNS, extrasaction="ignore")
            if new_file:
                writer.writeheader()
            writer.writerow(row)
        print(path.stem, flush=True)
    return levels_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--previews", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--no-flag", action="store_true", help="skip the quiet flag (for a partial folder)")
    args = parser.parse_args()
    levels_csv = process_folder(args.previews, args.out, args.device)
    if not args.no_flag:
        flag_quiet(levels_csv)


if __name__ == "__main__":
    main()
