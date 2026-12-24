# 00_data: preparing a song

Turns one song file into the song folder that every later step reads (report, section 4.1). The layout of the folder (`work/songs/<song_id>/`: stems, `beats.npz`, `sections.json`, `song.json`, `preparation.json`) is in `CONVENTIONS.md`.

| File | What it does |
|---|---|
| `prepare_song.py` | the four stages below, for one song |
| `song_tables.py` | reads a song folder and rebuilds the beat grid, the vocal activity and the phrase boundaries |

1. **Decode** to 44.1 kHz stereo 16-bit with ffmpeg.
2. **Separate** into four stems with Demucs `htdemucs` (one random shift, overlap 0.25, seed 0, FLAC 16-bit). `--trim-start-s` and `--trim-end-s` cut a non-musical intro or outro afterwards.
3. **Beats**: Beat This (checkpoint `final0`, no DBN) on the mono sum of the stems. Only the raw beats and downbeats are stored; the grid is rebuilt from them: a half-time song (below 80 BPM) gets its beats split in two, every beat moves to the strongest drum hit within ±28 ms, and the grid is smoothed to a locally constant tempo.
4. **Sections**: All-In-One (MLX port), given the stems so that it does not separate again.

The vocal activity is computed on a 50 ms grid with a threshold of max(−42 dB, P95 − 14 dB), gaps under 0.25 s closed and bursts under 0.15 s removed. The threshold is strict on purpose: the gaps between sung phrases must show, because exits are only allowed there (`10_choosing`).

The card `song.json` holds the genre and one short text per instrument stem; the prompts of `05_pair_model` and `06_full_system` are built from them.

## How to run

```bash
# main environment, ffmpeg on the PATH
python 00_data/prepare_song.py path/to/song.wav --id my_song --genre "…" \
    --other "…" --bass "…" --drums "…" \
    [--allin1 path/to/allin1-env/bin/allin1-mlx] [--device cpu --threads 4]
```

- `--genre`, `--other`, `--bass`, `--drums` are short texts, for example a genre name and "synth bass".
- All-In-One lives in its own environment (`requirements.txt`). Without `--allin1`, `sections.json` is not written; only `04_stems_only` and the whole-song form of `appendix_B/08_concert_drummer` need it.
- Each output is skipped if it exists; `--force` redoes everything. Other options: `--help`.

For a 4-minute song on an Apple Silicon CPU (4 threads): 1.5 to 3.5 min for Demucs, 4 to 25 s for Beat This, 45 to 105 s for All-In-One.

## What we found

- The stems are good enough for the drums and the bass to be reused as they are in the skeleton of the full system.
- Preparation is reproducible: rerunning Demucs on the CPU gives the same stems as our run on the Apple GPU, within −89 dB (development measurement, no table shipped).
- 27 songs are prepared. Three of them (Song 01, Song 13 and Song 23) are not dance-floor songs and are left out of the pairs.

## Limits

- Beat This sometimes misplaces downbeats (Song 28; one spurious downbeat at 3.0 s in Song 20, which `04_stems_only` drops). There is no automatic correction: the grid of Song 28 was rebuilt by hand.
- Song 28, Song 29 and Song 30 were prepared with `--demucs-call raw --beats-input mix`; their stems were made without a seed and differ slightly on a rerun.
- Song 28, Song 29 and Song 30 have no `sections.json`: the steps that need it cannot use them.
