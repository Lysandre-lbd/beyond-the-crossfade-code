"""Run the concert drummer on a song.

    python run_song.py excerpt <song folder> <config.json> [--degrees 0 1 2 3] [--kit <kit folder>] [--lines <known_lines.json>]
        30 to 48 s of the mix "song + drummer" at −16 LUFS, one file per degree of liberty
        →  work/08_concert_drummer/<song id>/excerpt_degree<k>.wav and excerpt.json (gains, sections, measures)
    python run_song.py song <song folder> [--kit <kit folder>] [--lines <known_lines.json>]
        the drummer alone (degree 2) over the whole song, at its level in the mix
        →  work/08_concert_drummer/<song id>/drummer_layer.wav (32-bit float: its peaks go above 1) and whole_song.json

The config file, the kit folder and the optional known lines are described in the README.
"""

import argparse
import json
import sys
from pathlib import Path

import librosa
import numpy as np
import pyloudnorm as pyln
import soundfile as sf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "10_choosing")]
from audio import SR, limiter  # noqa
from song import load_song  # noqa
from balance import PRESENCE_GAIN_DB, drums_over_voice, rms_db, sung_windows  # noqa
from drummer import (
    DRUMS_PLAYING_DB,
    RETAINED_DEGREE,
    Scene,
    log_mel,
    mel_correlation,
    play,
    whole_song_scene,
)  # noqa
from hits import detect_hits, peaks_over_100ms, read_drum_stem  # noqa
from kit import DEFAULT_KIT_DIR, load_kit  # noqa

# ---- settings
# every excerpt at the same integrated loudness (BS.1770), so that louder is not heard as better
LOUDNESS_LUFS = -16.0
LIMITER_THRESHOLD = 0.89  # peaks held by the project's look-ahead limiter (about −1 dBFS)
FADE_IN_S, FADE_OUT_S = 0.01, 0.3
# which degrees are compared, to know whether two will sound the same
CORRELATION_PAIRS = ((1, 0), (2, 1), (3, 2), (3, 0))
INTERLUDE_OFFSET_DB = -5
OUT = ROOT / "work/08_concert_drummer"


def read_line_times(path):
    path = Path(path)
    return json.load(open(path))["times_s"] if path.exists() else []


def prepare(song_folder, lines_path):
    """What both forms need: the song, the hit table of its drum stem, the known lines."""
    song = load_song(song_folder)
    drum_stem = read_drum_stem(song_folder)
    hits = peaks_over_100ms(detect_hits(drum_stem), drum_stem)
    lines = read_line_times(lines_path or Path(song_folder) / "known_lines.json")
    return song, drum_stem, hits, lines


def master(mix, meter):
    """Bring a mix to −16 LUFS, hold its peaks, fade both ends. Returns (audio, loudness, lowest limiter gain in dB)."""
    z, limiter_db, _ = limiter(
        (mix * 10 ** ((LOUDNESS_LUFS - meter.integrated_loudness(mix)) / 20)).astype(np.float32),
        thr=LIMITER_THRESHOLD,
    )
    k, q = int(FADE_IN_S * SR), int(FADE_OUT_S * SR)
    z[:k] *= np.linspace(0, 1, k)[:, None]
    z[-q:] *= np.linspace(1, 0, q)[:, None]
    return z, round(float(meter.integrated_loudness(z)), 2), round(limiter_db, 1)


def run_excerpt(song_folder, config_path, degrees, kit_dir, lines_path):
    song, drum_stem, hits, lines = prepare(song_folder, lines_path)
    cfg = json.load(open(config_path))["excerpts"][song.id]
    scene = Scene(
        song,
        cfg["start_s"],
        cfg["end_s"],
        [tuple(b) for b in cfg["boundaries"]],
        cfg["first_section"],
    )
    follow_kit, extra_kit = load_kit(kit_dir)
    r = play(scene, hits, drum_stem, follow_kit, extra_kit, lines, degrees)
    st = scene.stems
    meter = pyln.Meter(SR)
    out = OUT / song.id
    out.mkdir(parents=True, exist_ok=True)
    # the song with its voice forward; the music is not lowered
    base = r["voice"] + st["drums"] + st["bass"] + st["other"]
    arms, mels = {}, {}
    for degree, layer in r["layers"].items():
        mix = base + layer
        arms[degree] = dict(
            added_drums_vs_mix_db=round(rms_db(layer) - rms_db(mix), 1),
            voice_vs_mix_db=round(rms_db(r["voice"]) - rms_db(mix), 1),
            other_vs_mix_db=round(rms_db(st["other"]) - rms_db(mix), 1),
            extra_onsets=(
                int(
                    len(
                        librosa.onset.onset_detect(
                            y=r["extras"][degree].mean(1), sr=SR, hop_length=256
                        )
                    )
                )
                if degree
                else 0
            ),
            log=r["logs"].get(degree),
        )
        z, loudness, limiter_db = master(mix, meter)
        sf.write(out / f"excerpt_degree{degree}.wav", z, SR, subtype="PCM_24")
        arms[degree].update(loudness_lufs=loudness, limiter_db=limiter_db)
        mels[degree] = log_mel(z)
    correlations = {
        f"{a}/{b}": mel_correlation(mels[a], mels[b])
        for a, b in CORRELATION_PAIRS
        if a in mels and b in mels
    }
    info = dict(
        song=song.id,
        excerpt=dict(
            start_s=round(scene.t0, 2),
            end_s=round(scene.t1, 2),
            duration_s=round(scene.duration(), 2),
        ),
        common=dict(
            gains_db=dict(
                voice=r["voice_db"],
                voice_presence=PRESENCE_GAIN_DB,
                added_over_original_drums=r["added_db"],
                other=0.0,
            ),
            sections=[
                dict(start_s=round(a, 2), end_s=round(b, 2), label=label)
                for a, b, label in scene.sections
            ],
            voice_silences_s=[[round(a, 2), round(b, 2)] for a, b in r["gaps"]],
            accents_on_known_lines=len(r["accents"]),
            correlations=correlations,
        ),
        degrees={str(k): v for k, v in arms.items()},
    )
    json.dump(info, open(out / "excerpt.json", "w"), indent=1)
    print(
        song.id,
        f"{scene.duration():.1f} s",
        "voice",
        r["voice_db"],
        "dB, added kit",
        r["added_db"],
        "dB over the song's drums;",
        correlations,
        {
            k: (v["added_drums_vs_mix_db"], v["extra_onsets"], v["limiter_db"])
            for k, v in arms.items()
        },
        flush=True,
    )
    return info


def run_song(song_folder, kit_dir, lines_path):
    song, drum_stem, hits, lines = prepare(song_folder, lines_path)
    segments = json.load(open(Path(song_folder) / "sections.json"))["segments"]
    scene = whole_song_scene(song, segments)
    follow_kit, extra_kit = load_kit(kit_dir)
    r = play(scene, hits, drum_stem, follow_kit, extra_kit, lines, (RETAINED_DEGREE,))
    # the layer on the time line of the song
    st = song.stems
    n = len(st["drums"])
    layer = r["layers"][RETAINED_DEGREE]
    full = np.zeros((n, 2), np.float32)
    length = min(len(layer), n - scene.i0)
    full[scene.i0 : scene.i0 + length] = layer[:length]
    # how far the drums are in front of the voice, with the layer at INTERLUDE_OFFSET_DB and the voice not raised
    lower = 10 ** (INTERLUDE_OFFSET_DB / 20)
    windows = sung_windows(st["vocals"])
    _, worst, n_windows = drums_over_voice(st["drums"] + full * lower, st["vocals"], windows)
    _, worst_original, _ = drums_over_voice(st["drums"], st["vocals"], windows)
    playing = np.abs(st["drums"]).mean(1) > 10 ** (DRUMS_PLAYING_DB / 20)
    info = dict(
        song=song.id,
        degree=RETAINED_DEGREE,
        voice_gain_db=r["voice_db"],
        added_over_original_drums_db=r["added_db"],
        sections=[[a, b, label] for a, b, label in scene.sections],
        start_s=round(scene.t0, 3),
        layer_at_minus_5db_vs_original_drums_db=round(
            rms_db(full[playing] * lower) - rms_db(st["drums"][playing]), 1
        ),
        drums_minus_voice_worst_sung_3s_db=dict(
            original=round(worst_original, 1),
            with_layer_at_minus_5db=round(worst, 1),
            voice_not_raised=True,
        ),
        sung_windows=n_windows,
        layer_peak=round(float(np.abs(full).max()), 2),
    )
    out = OUT / song.id
    out.mkdir(parents=True, exist_ok=True)
    sf.write(out / "drummer_layer.wav", full, SR, subtype="FLOAT")
    json.dump(info, open(out / "whole_song.json", "w"), indent=1)
    print(song.id, {k: v for k, v in info.items() if k != "sections"}, flush=True)
    return info


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("form", choices=("excerpt", "song"))
    p.add_argument("song_folder")
    p.add_argument("config", nargs="?")
    p.add_argument(
        "--degrees", type=int, nargs="+", default=[RETAINED_DEGREE], choices=(0, 1, 2, 3)
    )
    p.add_argument("--kit", default=str(DEFAULT_KIT_DIR))
    p.add_argument("--lines", default=None)
    a = p.parse_args()
    if a.form == "excerpt":
        if not a.config:
            p.error("excerpt needs a config file (see config.example.json)")
        run_excerpt(a.song_folder, a.config, tuple(a.degrees), a.kit, a.lines)
    else:
        run_song(a.song_folder, a.kit, a.lines)


if __name__ == "__main__":
    main()
