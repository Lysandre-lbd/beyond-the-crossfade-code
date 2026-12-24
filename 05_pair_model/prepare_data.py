"""Training data for the pair model: the two songs without their vocals, cut into 60 s chunks.

Songs are read from the song folders of CONVENTIONS.md (work/songs/<id>/stems/*.flac and song.json).

Usage:
  python prepare_data.py <songs_dir> <song_a> <song_b> <out_dir>
  -> <out_dir>/audio/<song>_<start_s>.wav, <out_dir>/prompt_config.json, <out_dir>/manifest.json
"""

import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

SAMPLE_RATE = 44100
CHUNK_LATENTS = 646  # chunk length in Stable Audio 3 latents (60 s)
SAMPLES_PER_LATENT = 4096  # Stable Audio 3 codec hop
CHUNK_SAMPLES = CHUNK_LATENTS * SAMPLES_PER_LATENT
HOP_SECONDS = 5  # one chunk every 5 s
SILENCE_THRESHOLD = 1e-3  # first and last sample above this bound the usable audio
INSTRUMENTAL_STEMS = ("drums", "bass", "other")  # no vocals: an interlude has no voice


def load_instrumental(song_dir):
    """Sum drums + bass + other, trimmed to the shortest stem."""
    mix = None
    for stem in INSTRUMENTAL_STEMS:
        y, sr = sf.read(song_dir / "stems" / f"{stem}.flac", dtype="float32", always_2d=True)
        assert sr == SAMPLE_RATE, f"{song_dir.name}/{stem}: {sr} Hz, expected {SAMPLE_RATE}"
        mix = y if mix is None else mix[: min(len(mix), len(y))] + y[: min(len(mix), len(y))]
    return mix


def chunk_starts(mix):
    """A chunk every 5 s between the first and the last non-silent sample, plus one chunk ending on the last."""
    loud = np.abs(mix).max(1) > SILENCE_THRESHOLD
    first = int(np.argmax(loud))
    end = len(mix) - int(np.argmax(loud[::-1]))
    starts = list(range(first, end - CHUNK_SAMPLES, HOP_SECONDS * SAMPLE_RATE))
    if end - CHUNK_SAMPLES > first:
        starts.append(end - CHUNK_SAMPLES)
    return sorted(set(starts)), first, end


def write_chunks(song_id, mix, out_audio):
    """16-bit WAV chunks named <song>_<start in whole seconds>."""
    starts, first, end = chunk_starts(mix)
    names = []
    for start in starts:
        name = f"{song_id}_{start // SAMPLE_RATE:04d}"
        sf.write(
            out_audio / f"{name}.wav",
            np.clip(mix[start : start + CHUNK_SAMPLES], -1, 1),
            SAMPLE_RATE,
            subtype="PCM_16",
        )
        names.append(name)
    print(
        f"{song_id}: {len(names)} chunks, from {first / SAMPLE_RATE:.1f} to {end / SAMPLE_RATE:.1f} s"
    )
    return names


def prompt_text(desc_a, desc_b):
    """The fixed text given to the model at every step: genres, then instruments of both songs."""
    instruments = list(desc_a["instruments"].values()) + list(desc_b["instruments"].values())
    return (
        f"TrackType: Music, VocalType: Instrumental, Genre: {desc_a['genre']}, {desc_b['genre']}. "
        f"A polished instrumental passage. Instruments: {', '.join(instruments)}."
    )


def prompt_config(text):
    """The trainer's prompt configuration: always the fixed text, no tags, no file paths."""
    return dict(
        use_tags=False,
        use_paths=False,
        use_fixed=True,
        fixed_text=text,
        balance=dict(tags=0, paths=0, fixed=100),
        trigger="",
        trigger_pct=0,
    )


def main(songs_dir, song_a, song_b, out_dir):
    songs_dir, out_dir = Path(songs_dir), Path(out_dir)
    (out_dir / "audio").mkdir(parents=True, exist_ok=True)
    names = []
    for song in (song_a, song_b):
        names += write_chunks(song, load_instrumental(songs_dir / song), out_dir / "audio")
    descs = [json.load(open(songs_dir / s / "song.json")) for s in (song_a, song_b)]
    text = prompt_text(*descs)
    json.dump(prompt_config(text), open(out_dir / "prompt_config.json", "w"), indent=1)
    json.dump(
        dict(
            songs=[song_a, song_b],
            chunks=names,
            text=text,
            content="drums + bass + other, vocals removed",
        ),
        open(out_dir / "manifest.json", "w"),
        indent=1,
        ensure_ascii=False,
    )
    print(len(names), "chunks; text:", text)


if __name__ == "__main__":
    if len(sys.argv) != 5:
        raise SystemExit(__doc__)
    main(*sys.argv[1:])
