"""The recorded drum kit the drummer plays: "Acoustic Kit Two Handed" by crash_noise_division, CC0 (public domain).

The samples are not shipped: download AcousticKitTwoHanded.xrni (link and SHA-256 in the README), then unpack it once:
    python kit.py <AcousticKitTwoHanded.xrni> [<output folder>]        (default output: work/kits/acoustic_kit_two_handed)

An .xrni file is a zip archive of mono FLAC samples named "SampleNN (kick stop 5).flac". Each one becomes "kick_stop_5.wav",
stereo, 32-bit float, converted by ffmpeg (the FLAC files are 32-bit, which libsndfile does not read).
The kit has kick, snare (centre, edge, rim) and hi-hat (closed, open). It has no tom and no cymbal.
"""

import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "10_choosing")]
from audio import SR  # noqa

DEFAULT_KIT_DIR = ROOT / "work/kits/acoustic_kit_two_handed"
FADE_OUT_S = 0.03  # every sample ends with a 30 ms fade, so that cutting it short never clicks

# ---- which samples play which stroke
# The hits that follow the song's drums: several samples per kind, played in turn, so that none comes twice in a row.
# Each entry: sample names, longest time the sample may ring (s).
FOLLOW = dict(
    K=(["kick_stop_5", "kick_stop_4"], 1.0),
    S=(["snare_center_r_4", "snare_center_l_4", "snare_center_r_3", "snare_center_l_3"], 1.0),
    H=(
        [
            "hat_closed_r_5",
            "hat_closed_l_5",
            "hat_closed_r_4",
            "hat_closed_l_4",
            "hat_closed_r_3",
            "hat_closed_l_3",
        ],
        0.6,
    ),
)
# The strokes the drummer adds on its own: accents, build-up, breaks, rolls.
#   S strong snare, s softer snare (rolls alternate S and s), E snare edge (ghost notes), R rim click, K kick, O open hi-hat
EXTRA = dict(
    S=(["snare_center_r_4", "snare_center_l_4"], 1.0),
    s=(["snare_center_r_3", "snare_center_l_3"], 1.0),
    E=(["snare_edge_r_2", "snare_edge_l_2"], 0.8),
    R=(["snare_rim_r_2", "snare_rim_l_2"], 0.6),
    K=(["kick_stop_5", "kick_stop_4"], 1.0),
    O=(["hat_open_r_4", "hat_open_l_4"], 0.6),
)


def unpack(xrni_path, out_dir=DEFAULT_KIT_DIR):
    """Unzip the instrument and convert every sample to a stereo float WAV named after the text between the brackets."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(xrni_path) as z:
        for name in z.namelist():
            if not name.lower().endswith(".flac") or "(" not in name:
                continue
            flac = z.extract(name, tmp)
            wav = out_dir / (
                name[name.index("(") + 1 : name.rindex(")")].replace(" ", "_") + ".wav"
            )
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-y",
                    "-i",
                    flac,
                    "-ac",
                    "2",
                    "-c:a",
                    "pcm_f32le",
                    str(wav),
                ],
                check=True,
            )
            count += 1
    print(count, "samples written to", out_dir.name)


def load_samples(kit_dir, names, cap_s):
    """Read samples, cut them to cap_s and fade their last 30 ms: [(name, float32 (n, 2))]."""
    out = []
    for name in names:
        y, sr = sf.read(Path(kit_dir) / f"{name}.wav", dtype="float32", always_2d=True)
        assert sr == SR, f"{name}: {sr} Hz, expected {SR}"
        y = y[: int(cap_s * SR)].copy()
        k = int(FADE_OUT_S * SR)
        y[-k:] *= np.linspace(1, 0, k)[:, None]
        out.append((name, y))
    return out


def load_kit(kit_dir=DEFAULT_KIT_DIR):
    """(samples that follow the song's drums, samples of the added strokes)."""
    return (
        {k: load_samples(kit_dir, names, cap) for k, (names, cap) in FOLLOW.items()},
        {k: load_samples(kit_dir, names, cap) for k, (names, cap) in EXTRA.items()},
    )


if __name__ == "__main__":
    unpack(sys.argv[1], *(sys.argv[2:3]))
