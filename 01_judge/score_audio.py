"""score(x_audio, y_audio): does Y follow X well? The judge on any two sounds.

It redoes the training chain: Demucs removes the vocals from the whole sound given, the peak is brought
under 0.99, mono 24 kHz, the LAST 8 s of X and the FIRST 8 s of Y are kept (the junction), each window is
encoded ALONE by frozen MERT, and the judge scores the pair.

    from score_audio import AudioJudge
    judge = AudioJudge("path/to/judge.pt")
    note = judge.score("end_of_A.wav", "start_of_B.wav")

A score has no unit: compare it only with other scores of the same judge for the same junction
(for example several candidate interludes). Pass remove_vocals=False for sounds that already have no vocals.
"""
import argparse
from pathlib import Path

import librosa
import numpy as np
import torch

import extract_mert
import remove_vocals
from judge_model import load_judge

# ---- settings
WINDOW_S = extract_mert.WINDOW_S          # 8 s on each side of the junction
DEMUCS_RATE = remove_vocals.DEMUCS_RATE   # 44.1 kHz
MERT_RATE = extract_mert.MERT_RATE        # 24 kHz


class AudioJudge:
    def __init__(self, checkpoint_path, device="cpu", remove_vocals=True):
        self.device = device
        self.judge, self.metadata = load_judge(checkpoint_path, device)
        self.remove_vocals = remove_vocals
        self._demucs = None
        self._mert = None

    def _demucs_model(self):                     # loaded on first use
        if self._demucs is None:
            self._demucs = remove_vocals.load_demucs(self.device)
        return self._demucs

    def _mert_model(self):
        if self._mert is None:
            self._mert = extract_mert.load_mert(self.device)
        return self._mert

    @staticmethod
    def _read(audio):
        """A path, or a (signal, rate) couple; returns stereo 44.1 kHz, at least 8 s long."""
        if isinstance(audio, (str, Path)):
            stereo = remove_vocals.read_stereo_44k(audio)
        else:
            signal, rate = audio
            signal = np.asarray(signal, dtype=np.float32)
            if rate != DEMUCS_RATE:
                signal = librosa.resample(signal, orig_sr=rate, target_sr=DEMUCS_RATE)
            stereo = np.stack([signal, signal]) if signal.ndim == 1 else signal
        if stereo.shape[1] < WINDOW_S * DEMUCS_RATE:
            raise ValueError(f"sound of {stereo.shape[1] / DEMUCS_RATE:.1f} s: at least {WINDOW_S:.0f} s are needed")
        return stereo.astype(np.float32)

    def junction_window(self, audio, side):
        """The 8 s next to the junction, vocal-free, mono 24 kHz: side='end' for X, 'start' for Y."""
        stereo = self._read(audio)
        if self.remove_vocals:
            stereo = remove_vocals.without_vocals(self._demucs_model(), stereo, self.device)
        stereo, _ = remove_vocals.limit_peak(stereo)
        mono = librosa.resample(stereo.mean(0), orig_sr=DEMUCS_RATE, target_sr=MERT_RATE)
        size = int(WINDOW_S * MERT_RATE)
        return mono[-size:] if side == "end" else mono[:size]

    @torch.no_grad()
    def score(self, x_audio, y_audio):
        windows = [self.junction_window(x_audio, "end"), self.junction_window(y_audio, "start")]
        vectors = extract_mert.encode_windows_alone(self._mert_model(), windows, self.device)   # (2, 16, 768)
        return float(self.judge(vectors[:1], vectors[1:]).item())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("x_audio", type=Path)
    parser.add_argument("y_audio", type=Path)
    parser.add_argument("--keep-vocals", action="store_true", help="the sounds already have no vocals")
    args = parser.parse_args()
    print(AudioJudge(args.checkpoint, remove_vocals=not args.keep_vocals).score(args.x_audio, args.y_audio))


if __name__ == "__main__":
    main()
