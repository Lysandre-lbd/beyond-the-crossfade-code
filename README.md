# Beyond the Crossfade

This repository is the cleaned-up release of our working repository: the code was reorganised by step, commented and run again from end to end, and the result tables shipped here are the ones the report quotes. The working history, the audio and the trained models are not included.

- **Report:** [`report.pdf`](report.pdf), the final report.
- **Slides:** [`slides.pdf`](slides.pdf), slides of the presentation of 2 December, made before the listening study.
- **Demonstration:** [`demo_site.pdf`](demo_site.pdf) describes the demonstration site, where the clips can be heard. The site is private; the access key is given to the course staff separately.

Between two songs, a streaming service cuts or crossfades. This project generates a third gesture, borrowed from the stage: an *interlude*, a few bars of new music that leave the first song (A) and lead into the second (B). A small adapter of a frozen audio diffusion model (Stable Audio 3) is overfitted on the pair of songs, and rewrites a *skeleton*, a rough montage of their real instrument tracks; written rules choose the cut points and the render, so nobody chooses by ear. To evaluate it, a self-supervised *precedence judge* learns whether one passage can follow another, and a blind listening study with thirteen external listeners compares the interlude with a hard cut, with crossfades and with the pretrained model.

This is the code of the final report "Beyond the Crossfade: Generating a Musical Interlude Between Two Songs" (IFT-7030, Machine Learning and Signal Processing, Université Laval, autumn 2026), by Lysandre Laborde and Kaan Özen. Section, figure and table numbers below are those of the report.

## Map: report → folder

Each step is one folder with its own `README.md`; its result tables are in [`results/`](results/) under the same path.

| Report | Folder |
|---|---|
| Sec. 4.1 data preparation (stems, beats) | [`00_data`](00_data/) |
| Sec. 3.1 the precedence judge; Sec. 4.2 (RQ1), Table 2 | [`01_judge`](01_judge/) |
| Sec. 4.1 the references CUT, XF, XF+ | [`02_baselines`](02_baselines/) |
| Sec. 3.2 design 1, pretrained inpainting (INP) | [`03_pretrained`](03_pretrained/) |
| Sec. 3.2 design 2, real stems only | [`04_stems_only`](04_stems_only/) |
| Sec. 3.2 design 3, pair model alone (PM); Sec. 3.3 step 1, learn the pair; Table 4; Sec. 4.3, 3.75 with the pair model against 3.5 without ([`with_without_pair_model.md`](results/05_pair_model/with_without_pair_model.md)) | [`05_pair_model`](05_pair_model/) |
| Sec. 3.3 steps 2–3, skeleton and repaint | [`06_full_system`](06_full_system/) |
| Sec. 4.2 (RQ1), the judge on our interludes | [`07_blind_test`](07_blind_test/) |
| Sec. 3.3 step 4, the cut points | [`10_choosing`](10_choosing/) |
| Sec. 3.3 step 4, the render kept (gates, duplicates, production quality) | [`11_selection`](11_selection/) |
| Sec. 4.5 (RQ4), Fig. 5b: existing metrics; the judge at the two junctions (about 0.5) is in [`results_v3.md`](results/14_listening_study/results_v3.md) | [`13_metrics`](13_metrics/), [`14_listening_study`](14_listening_study/) |
| Sec. 4.1 and 4.3 (RQ2), Fig. 4, Fig. 5a, Table 3, Appendix A: the listening study | [`14_listening_study`](14_listening_study/) |
| Sec. 4.4 (RQ3): the run with nobody in the loop; its last sentence, "the skeleton decides", is backed by [`skeleton_decides_not_seed.md`](results/10_choosing/skeleton_decides_not_seed.md) | [`15_census`](15_census/) |
| Sec. 4.6: 6 of the 552 ordered pairs; the listeners' comments | [`10_choosing/pair_ready.py`](10_choosing/pair_ready.py); [`comments_themes.md`](results/14_listening_study/comments_themes.md) |
| Appendix B: the arrival in B | [`appendix_B/12_arrival_in_b`](appendix_B/12_arrival_in_b/) |
| Appendix C: final settings | the constants at the top of `01_judge/train_judge.py` and `judge_model.py`; `05_pair_model/train_pair_model.py` and `interlude_mask.py`; `06_full_system/skeleton.py`, `guide.py` and `generate.py`; `11_selection/gates.py` |
| not in the report | the rest of [`appendix_B/`](appendix_B/), [`extras/`](extras/), [`results/two_new_pairs/`](results/two_new_pairs/) |

The folder numbers follow the order of the work. `08`, `09` and `12` are under `appendix_B/`; `extras/07_pilot_blind_test` and `extras/13_zone_screening` are follow-ups of steps 07 and 13. `07_blind_test` holds the judge applied to our interludes; the blind tests themselves are `extras/07_pilot_blind_test` (pilot, the two authors) and `14_listening_study`.

The numbers of Sec. 4.3, Fig. 4 and Fig. 5 are computed from the anonymised grades (`results/14_listening_study/grades.csv`) by `python 14_listening_study/report_numbers.py`, which writes `report_numbers.md` next to them.

File names and tables call the systems by a letter; this table is the reference for the whole folder:

| Letter | System of the report |
|---|---|
| `C` | CUT, the hard cut |
| `X` | XF, the 8 s crossfade |
| `Xplus` | XF+, the beat-aligned crossfade with band-wise fades |
| `G` | INP, pretrained inpainting |
| `P`, `F2` | PM, the pair model alone (`F2` in the listening study) |
| `S`, `F1`, `F6` | Ours, the full system. In the listening study: `S` on pair 1 (and the earlier 8,000-step version on pair 3), `F1` on pairs 2 and 3 (with a pair model), `F6` on pairs 4 to 6 (without one) |
| `F` | Ours, the full system, in the files of `15_census` |

## Where it stands

- **RQ1, the judge** (`01_judge`, `07_blind_test`). On songs by artists never seen in training, the judge finds which of two passages comes first 93.2 % of the time, where a similarity measure is at 50 %; 71.8 % remain with one second of the song skipped between the two. On our interludes it locates defects but does not measure quality.
- **RQ2, the listening study** (`14_listening_study`). All thirteen external listeners grade our system above pretrained inpainting, by 1.1 points on the 5-point scale. Against the 8 s crossfade (+0.3) and the beat-aligned crossfade (−0.2), no difference is detected.
- **RQ3, nobody in the loop** (`15_census`). Of 22 candidate pairs, the rules found no admissible cut point for 10. The other 12 were run; 4 of them had a pair model. The full system gives a render that passes every gate on 7 of the 12 (3 of the 4 with a pair model, 4 of the 8 without), the pretrained model alone on 2 of the 12, the pair model alone on 3 of its 4. Nobody listened to these renders.
- **RQ4, existing metrics** (`13_metrics`). The Fréchet audio distance ranks the systems against the listeners, and Audiobox production quality does not separate them. Read at the two junctions, our judge loosely tracks the listeners' mean grade within a page (about 0.5; exploratory).
- **Appendix B** (`appendix_B/12_arrival_in_b`). The arrival in B was the defect one author marked most in development; three variants (instruments that retreat before B, a zone extended into B, a regenerated ending) brought no gain.

## Installation

We ran everything on a MacBook Pro (Apple M3 Pro, 36 GB), macOS, Python 3.12 (3.12 or later is required). **The generation steps need Apple Silicon**: they use the MLX port of Stable Audio 3, and we have not ported them to PyTorch. Everything else (data preparation, baselines, choosing, gates, analyses) runs on any CPU.

1. **Main environment** (every folder unless said otherwise):
   ```bash
   python3.12 -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   brew install ffmpeg rubberband        # or the equivalent on your system
   ```
2. **Stable Audio 3 with its MLX port** (`03_pretrained`, `05_pair_model`, `06_full_system`, `appendix_B/12_arrival_in_b`): clone `github.com/Stability-AI/stable-audio-3` (we used commit 790793b) and follow `optimized/mlx/README.md`; its `install.sh` downloads the medium model, whose licence you must accept. The folder `optimized/mlx` is `<sa3>` below. Run the port's own example once first: our scripts call it with `HF_HUB_OFFLINE=1`, so every model must already be in the local Hugging Face cache.
3. **Measures** (`13_metrics`, and the Audiobox step of `11_selection`): two more environments, listed in `13_metrics/README.md`. `AUDIOBOX_PY` below is the Python of the second one. Optional: All-In-One (sections of a song) in its own environment, for `04_stems_only` and `appendix_B/08_concert_drummer` only (`00_data/README.md`).

## Run it on your two songs

You need two songs you own as audio files; nothing here downloads music. Give each a short id without a hyphen (below, `first` and `second`); the pair is written `first-second`, A then B. Run from this folder, in the main environment. Everything is written under `work/`.

```bash
# 1. prepare each song: stems, beats, card (about 2 minutes per song); the texts go into the prompt of the generator
python 00_data/prepare_song.py path/to/first.wav  --id first  --genre "…" --other "…" --bass "…" --drums "…"
python 00_data/prepare_song.py path/to/second.wav --id second --genre "…" --other "…" --bass "…" --drums "…"

# 2. choose the cut points and check the skeleton dry (no generation) → work/pairs/first-second/choice.json
python 10_choosing/choose.py --songs work/songs --pair first-second

# 3. the three references at these cut points
python 02_baselines/baselines.py --songs work/songs --pairs work/pairs --pair first-second

# 4. (optional, about 1 h 10) a short pair model
python 05_pair_model/prepare_data.py work/songs first second work/pairs/first-second/05_pair_model/data
python 05_pair_model/train_pair_model.py encode <sa3> work/pairs/first-second/05_pair_model/data
python 05_pair_model/train_pair_model.py train  <sa3> work/pairs/first-second/05_pair_model/data \
       work/pairs/first-second/05_pair_model/model first-second --steps 2000 --phases 1

# 5. the full system: skeleton, repaint (six renders), voices, gates, duplicates
python 06_full_system/run_pair.py prepare  work/songs first second work/pairs/first-second/06_full_system \
       --choice work/pairs/first-second/choice.json --seeds 6
python 06_full_system/run_pair.py generate work/pairs/first-second/06_full_system --sa3 <sa3>
#    with the pair model of step 4, add to the line above:  --model "$(cat work/pairs/first-second/05_pair_model/model/model.txt)"
python 06_full_system/run_pair.py assemble work/songs work/pairs/first-second/06_full_system \
       --A first --B second --arm pre    # --arm lora with a pair model
```

The clips (the end of A, the interlude, the start of B) are in `work/pairs/first-second/06_full_system/final_<arm>/`; `results_<arm>.json` says which renders pass the gates and which one is kept.

- Step 4 trains 2,000 steps instead of the 8,000 of Appendix C (about 4 h 20 for the full three phases). On the one pair where we compared them, the short model passed the gates at least as often: 17 renders of 18 against 14.
- If `choose.py` says the pair is infeasible, try it the other way round, or another pair: close tempos and common notes help (`10_choosing`). Three optional files per song make the choice of the exit stricter (`lyrics.json`, `replayed.json`, `bridge_end.json`; format in `10_choosing/README.md`).

One command runs the whole chain on a pair (cut points, optional pair model, full system, INP and PM in the same gap, references, selection) and keeps the output of every step:

```bash
# activate the environment first (or add PY=<python>); add --train 2000 at the end to train a short pair model first
SA3=<sa3> AUDIOBOX_PY=<python with audiobox_aesthetics> ./run_two_songs.sh first second
```

[`results/two_new_pairs/`](results/two_new_pairs/) holds its output on two pairs we had never worked on (Song 18 → Song 20 with a 2,000-step pair model, Song 17 → Song 22 without one): the summary table and the gate results of every render. These two runs are not in the report, and nobody listened to the renders. For many pairs at once, see `15_census/run_census.py`.

## Data, and what is not provided

- Both the pair models and the judge can be retrained with this code, on your own audio.
- **No listening site**: it was private. How the clips were made, the analysis and the anonymised grades of the thirteen listeners (L01 to L13; the authors' own grades are kept apart) are in `14_listening_study`.
- **What a rerun gives.** Everything deterministic gives the shipped tables again. Three things differ on your machine: a render of the full system is not sample-identical from one run to the next (the gate verdicts are); the drummer tables of `appendix_B/08_concert_drummer` and the three `zone_*.csv` tables of `13_metrics` use the song name in their random draws, so other names give other draws; and the census plan read lyric and never-cut tables for 3 of its 12 pairs, which a song folder made from audio alone does not have.

There is no LICENSE file: all rights reserved (see [`NOTICE.md`](NOTICE.md), which also lists authorship, the third-party tools and their licences). File formats, folders, units and glossary: [`CONVENTIONS.md`](CONVENTIONS.md).
