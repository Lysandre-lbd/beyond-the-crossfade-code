"""Baseline 2 features: mean MFCCs (coefficients 1 to 19) of every 8 s window, a timbre description.

Usage:
    python mfcc_baseline.py --vocal-free ../work/judge/vocal_free --windows ../work/judge/mert/windows --out ../work/judge/mfcc
Writes <out>/<id>.npz with emb (n, 19) and debuts_s (n,), for the same windows as the MERT files.
"""
import argparse
from pathlib import Path

import librosa
import numpy as np

# ---- settings
RATE = 24000          # same reading as extract_mert.py
N_MFCC = 20           # coefficient 0 (overall loudness) is dropped, 1-19 are kept
WINDOW_S = 8.0


def window_mfcc(signal, start_s):
    window = signal[int(round(start_s * RATE)):int(round(start_s * RATE)) + int(WINDOW_S * RATE)]
    return librosa.feature.mfcc(y=window, sr=RATE, n_mfcc=N_MFCC)[1:].mean(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--vocal-free", type=Path, required=True)
    parser.add_argument("--windows", type=Path, required=True, help="MERT window files, for the list of starts")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for path in sorted(args.windows.glob("[!.]*.npz")):
        starts = np.load(path)["debuts_s"]
        signal, _ = librosa.load(args.vocal_free / f"{path.stem}.ogg", sr=RATE, mono=True)
        np.savez(args.out / path.name, emb=np.stack([window_mfcc(signal, s) for s in starts]), debuts_s=starts)


if __name__ == "__main__":
    main()
