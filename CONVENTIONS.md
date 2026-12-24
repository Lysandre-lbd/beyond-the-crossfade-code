# Conventions shared by every step

Steps import each other: keep the whole folder together. The song reader that the steps import is `10_choosing/song.py` (`load_song`), with `10_choosing/audio.py`; several also import `06_full_system` and `11_selection`. `14_listening_study/song.py` is the study's own reader, used by `make_excerpts.py` only.

- Each step is one folder with a `README.md`; its result tables are in `results/<same path>/`.
- Everything a step produces goes into `work/` at the root (`work/songs`, `work/pairs`, `work/judge`, `work/census`). `work/` holds audio and is not provided.
- Every script finds the root from its own location; other locations are command-line arguments, most with a default under `work/`.
- Settings are named constants at the top of each file.
- Times are in seconds from the start of the song (keys ending in `_s`), levels in dB, tempos in beats per minute. Audio is 44.1 kHz stereo.
- The system letters used in file names and tables (`C`, `X`, `Xplus`, `G`, `P`, `S`, `F`, `F1`, `F2`, `F6`) are defined once, in the letter table of `README.md`.

## Song folder (written by `00_data`)

```
work/songs/<song_id>/
  stems/{drums,bass,other,vocals}.flac   # Demucs htdemucs, 44.1 kHz stereo, FLAC 16-bit
  beats.npz          # bt_beats, bt_downbeats (seconds): raw output of Beat This
  sections.json      # optional (--allin1): {"tool", "bpm", "segments": [{"start", "end", "label"}]}
  song.json          # {"id", "title", "artist", "genre", "instruments": {"other", "bass", "drums"}}
  preparation.json   # settings, tool versions, timings
  lyrics.json  replayed.json  bridge_end.json   # optional annotations, not written by 00_data (format in 10_choosing/README.md)
```

`song_id` is a short lower-case key (`song18`; "Song 18" in the READMEs and tables) without a hyphen: a pair is written `<A>-<B>` and the code splits that name at the hyphen.

## Pair folder

```
work/pairs/<A>-<B>/
  choice.json        # 10_choosing: {"a", "b", "exit_s", "arrival_s", "feasible", "exits": [...], "rules": {...}, "checks": {...}}
  02_baselines/  03_pretrained/  04_stems_only/  05_pair_model/  06_full_system/   # one subfolder per step
  census/  pairs_file.json  run.log   # run_two_songs.sh only: selection (11_selection), pairs file (15_census/README.md), log
```

Run by hand, a generation step writes `tasks.json`, `raw_<arm>/`, `final_<arm>/` and `results_<arm>.json` directly in its subfolder (`06_full_system/`, `03_pretrained/`, `05_pair_model/render/`). `run_two_songs.sh` and `15_census/run_census.py` write them one level deeper, in one folder per exit kept: `s1/`, `s2/`, …

## Glossary

- *pair*: two songs in a given order, A then B;
- *cut points*: the *exit*, the instant where we leave A, and the *arrival*, the instant where B starts;
- *zone*: the stretch the generator writes between the exit and the arrival (it runs a few seconds into B);
- *gap*: the stretch left empty between A and B for a model to fill (`03_pretrained`, `05_pair_model`);
- *skeleton*: the montage of real stems that the full system repaints (`06_full_system`);
- *render*: one output of a generation step, which makes one render per *seed*;
- *clip*: the audio file a listener hears: the end of A, a transition or an interlude, the start of B;
- *page*: one pair of the listening study with all its clips, graded in one sitting (`group` in the study's files);
- *gate*: an automatic check that a render passes or fails, such as the *drop-out* gate: the sound falls 20 dB under A's level for 0.15 s or more (`11_selection/gates.py`);
- *design 1, 2, 3*: the three simple designs of Sec. 3.2 of the report: pretrained inpainting fills the gap (`03_pretrained`), a montage of real stems only (`04_stems_only`), the pair model fills the gap (`05_pair_model`);
- *full system* ("Ours"): the chain of `06_full_system` (skeleton, repaint, assembly), with or without a pair model;
- *system names*: CUT (hard cut), XF (8 s crossfade), XF+ (beat-aligned crossfade with band-wise fades), INP (pretrained inpainting, design 1), PM (pair model alone, design 3), Ours;
- *tier* of a pair (strict or broad): how close its two songs are in tempo and in notes (`10_choosing/README.md`);
- *grade*: a listener's rating of a clip, from 1 to 5; a *mark*: an instant the listener flags while the clip plays. The *listeners* are the thirteen external listeners of the study (`L01` to `L13`); the authors' own listening is "one of us".
