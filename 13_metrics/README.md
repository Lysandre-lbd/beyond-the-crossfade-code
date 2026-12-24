# 13_metrics: do existing audio measures follow the listeners?

Section 4.5 (RQ4) and Fig. 5b of the report. Some thirty measures against one author's grades on 100 clips; FAD and Audiobox
production quality per system on 534 renders. No measure follows the grades: listeners judge the transition (`14_listening_study`).
Windows: whole clip (E), transition zone (Z), 8 s around the arrival in B (W8). Each script's docstring defines its measures.

| File | What it does |
|---|---|
| `common.py`, `zone_common.py` | shared: clip table, windows, audio decoding, wait on free memory, resumable result files; criterion and expected directions used by [`extras/13_zone_screening`](../extras/13_zone_screening/) (follow-up, not in the report) |
| `handmade_measures.py` | signal measures: roughness, harmonicity, phase at the arrival, tempo stability, timbre slope, level jump, drop-out, key distance |
| `mert_measures.py`, `clap_tunejury_measure.py` | MERT-v1-95M: FAD and KAD against a reference set; LAION-CLAP (distance to the reference set, KAD, zone against A and B) and TuneJury |
| `audiobox_measure.py`, `songeval_measure.py`, `muqeval_measure.py` | Audiobox Aesthetics, four axes (production quality is `ab_PQ_*`); SongEval (five axes); MuQ-Eval A1 |
| `demucs_stems.py`, `cocola_measure.py` | Demucs stems of every clip, then COCOLA on them |
| `judge_measure.py`, `judge_adapter/score.py` | the precedence judge of `01_judge` at the entry, at the arrival and inside the zone; the adapter gives it the interface the script calls |
| `ceiling.py`, `correlations.py` | how well the grades agree with themselves (91 clips graded twice); the table: every measure against the grades |
| `zone_embed.py`, `zone_describe.py` | Fig. 5b: MERT frames, CLAP slices, key, tempo and production quality of each render and real passage, then the per-system tables |

## How to run

Two Python environments, everything on the CPU:

| Environment | Packages | Scripts |
|---|---|---|
| Signal measures | numpy, scipy, essentia, librosa, torch, transformers, demucs | `handmade_measures.py`, `mert_measures.py`, `demucs_stems.py`, `judge_measure.py`, `zone_embed.py list` and `mert` |
| Audio models | audiobox_aesthetics, laion_clap, muq, hydra-core, omegaconf, lightning | `audiobox_measure.py`, `songeval_measure.py`, `muqeval_measure.py`, `clap_tunejury_measure.py`, `cocola_measure.py`, `zone_embed.py clap` and `audiobox` |
| Either (numpy, scipy) | | `ceiling.py`, `correlations.py`, `zone_describe.py` |

SongEval, MuQ-Eval, TuneJury and COCOLA are cloned and given with `--…-code`. Third-party tools and licences: see `../NOTICE.md`. The measures against the grades, from this folder (every measure script resumes after a stop):
```bash
CLIPS=my_clips.csv; OUT=../work/metrics
python handmade_measures.py --clips $CLIPS --out $OUT/measures
python mert_measures.py     --clips $CLIPS --out $OUT/measures --reference my_reference_songs/
python audiobox_measure.py  --clips $CLIPS --out $OUT/measures
python songeval_measure.py  --clips $CLIPS --out $OUT/measures --songeval-code SongEval/
python muqeval_measure.py   --clips $CLIPS --out $OUT/measures --muqeval-code MuQ-Eval/
python clap_tunejury_measure.py --clips $CLIPS --out $OUT/measures --tunejury-code TuneJury/ --reference my_reference_songs/
python demucs_stems.py      --clips $CLIPS --stems $OUT/stems
python cocola_measure.py    --clips $CLIPS --out $OUT/measures --stems $OUT/stems --cocola-code cocola/ --weights COCOLA_HP_v1.ckpt
python judge_measure.py     --clips $CLIPS --out $OUT/measures --judge-code judge_adapter --weights <judge checkpoint> --cache $OUT/judge_cache
python ceiling.py           --clips $CLIPS --out ../results/13_metrics/ceiling.json
python correlations.py      --clips $CLIPS --measures $OUT/measures --ceiling ../results/13_metrics/ceiling.json --out ../results/13_metrics
```
- **Clip table** (CSV, one row per graded clip): `clip_id`, `file`, `zone_start_s`, `zone_end_s`, `duration_s`, `pair`, `family`,
  `zone_generated`, `blind_system`, `author_mean`, `mean_grade`, `author_grades`, `second_listener_grades`.
- **Not provided**: the reference set (ours: 70 thirty-second excerpts of the judge's corpus) and the judge weights (`01_judge`).

The FAD relative to real music (Fig. 5b). Columns of `my_renders.csv`: `clip_id, file, zone_start_s, zone_end_s, pair, system`, with `pair` written `<songA>-<songB>`.
```bash
W=../work/metrics_zone
python zone_embed.py list     --renders my_renders.csv --songs ../work/songs --work $W
python zone_embed.py mert     --work $W                       # signal-measures environment
python zone_embed.py clap     --work $W                       # audio-models environment
python zone_embed.py audiobox --work $W [--known-pq $OUT/measures/audiobox.json]
python zone_describe.py --work $W --out ../results/13_metrics [--known-pq $OUT/measures/audiobox.json]
```

## What we found

**Thirty measures against one author's grades** (`results/13_metrics/correlations.md`, 89 rows; `ceiling.json`). One of us graded 100 clips,
91 of them twice: the two listenings agree at ρ = 0.66 within a pair, a ceiling of 0.89 for any measure (Spearman–Brown). Rule written
beforehand: useful = within-pair ρ of at least 0.4 in the expected direction, and the systems of the pilot blind test in the listeners' order.

Legend of `correlations.csv` (one row per measure and window; `correlations.md` shows its oriented columns):
- `measure`: family label, numbered as in `correlations.py`: 1a CLAP distance, 1b KAD CLAP, 1c CLAP zone against A or B, 1d KAD MERT,
  1e FAD MERT, 2 Audiobox, 3a SongEval, 3b MuQ-Eval, 4 TuneJury, 5a–5c COCOLA, 6a roughness, 6b harmonicity, 7a phase at the arrival,
  7b tempo stability, 8a the judge, 8b timbre slope, 8c level jump, 8d dip, 8e key distance. `key`, `window` (WA = 8 s around the zone start), `source`: its name, window and result file.
- `rho_all`, `rho_pair`, `rho_blind` (each with `p_` and `n_`): Spearman ρ with the grade over all clips; with measure and grade
  centred on their pair mean (pairs of at least 3 clips); over the 12 clips of the pilot blind test.
- `expected_direction` (+1: larger is better; −1: smaller) and `oriented_*`: the same ρ times that direction.
- `S`, `P`, `X`, `G`: mean of the measure on the clips of each system of the pilot blind test; `control_order`: True when, once
  oriented, S comes before P and P before X and G. `verdict`: the rule above.

- **No measure is useful.** The best, Audiobox production quality on the zone, reaches +0.41 against a ceiling of 0.89, and fails the order check. Next: KAD with CLAP +0.38, TuneJury +0.35, the judge at the arrival +0.33.
- **Four quality predictors rank the crossfade first** on the pilot blind test (SongEval, MuQ-Eval, TuneJury, Audiobox production complexity), where the two listeners put it last (1.83 out of 5, tied with INP).
- The judge's mean inside the zone goes the wrong way (−0.41); at the two junctions it does better (`14_listening_study`).

**FAD and production quality per system** (Fig. 5b; `results/13_metrics/zone_situate.csv`, column `fad_mert_ratio`). The generated zone alone,
on the 534 renders of `15_census` and `14_listening_study`. Real music: passages of 32.5 s from the 19 songs of these renders, without vocals; half is the
reference, the other half (control) gives the floor. Each system is compared with the real music of its own songs; the ratio says how many times farther than real music it is.

| System (letters: top `README.md`) | Renders | FAD MERT ratio | FAD CLAP ratio | Audiobox PQ |
|---|---|---|---|---|
| INP (G) | 222 | ×1.7 | ×3.2 | 7.84 |
| PM (P) | 102 | ×1.8 | ×2.9 | 8.10 |
| the earlier 8,000-step version of ours (S) | 30 | ×2.3 | ×2.2 | 7.88 |
| full system with a pair model (F1) | 72 | ×2.4 | ×3.2 | 8.04 |
| full system without a pair model (F6) | 108 | ×2.4 | ×2.7 | 7.93 |
| real music (control half) | 58 | ×1 | ×1 | 7.80 |

- **The FAD ranks the systems in the opposite order to the listeners**: INP closest to real music (×1.7), then PM (×1.8), the
  full system farthest (×2.4). A bridge between two songs is, on purpose, not an ordinary passage of either.
- **Audiobox production quality is flat**: 7.8 to 8.1 for the systems, 7.8 for real music.
- Key and tempo do not separate the systems either (`zone_describe.csv`; the one pair rendered by all five systems is in `zone_same_pair.csv`).

## Limits

- One author graded the 100 clips; only the 12 clips of the pilot blind test have a second listener.
- The FAD is a distance to the real music of our own songs, not to a large public corpus; the systems were not rendered on the same pairs.
- The KAD draws frames with one random generator per run, so its value depends on the clips measured before.
