# 14_listening_study: the online listening study (clips, key, analysis; without the website)

This folder builds the clips of the listening study (section 4.3 and Appendix A of the report), keeps their key, and
analyses the answers. The study has six pages, one pair of songs per page; in the files a page is a `group`.

| File | What it does |
|---|---|
| `study_design.json`, `song.py` | The six pages and their systems; the reader of a song folder (`CONVENTIONS.md`). |
| `make_excerpts.py` | One clip per system and page, same cut points, same length, same loudness; removes near-duplicates; writes the key. `v2` cuts the clips at equal length and sets the loudness; `v3` then moves CUT, XF and XF+ to the moment our interlude changes style and adds 4 s of B: its output is what the listeners heard. |
| `reference_transitions.py` | Builds CUT (hard cut), XF (8 s crossfade) and XF+ (beat-aligned crossfade with band-wise fades, Rubber Band) from the full mix of each song. |
| `run_measures.sh`, `merge_measures.py` | Run the measures of `13_metrics` on the clips and merge them into one table. |
| `analyse_answers.py` | The analysis written before any grade came in (H1 to H3). |
| `export_grades.py` | Writes `grades.csv`: one row per grade, anonymised. |
| `report_numbers.py` | From `grades.csv`, the numbers of section 4.3, Fig. 4, Fig. 5 and Table 3. |

## The study

- **Question shown under each clip**: "What is the quality of this passage (transition or interlude), from the first song
  to the second?", graded from 1 (bad) to 5 (excellent), with a box "I heard a defect or a cut".
- **Clips**: on a page every clip is the same passage at the same length, at −18 LUFS (`make_excerpts.py` starts from a
  −16 LUFS target and lowers it when a peak would pass −1 dBFS), under random names and in random order.
- **Systems** (letters: top `README.md`): CUT, XF, XF+, INP (pretrained inpainting), PM (pair model alone, `F2` here) and
  Ours. Ours is the `recipe` field of `study_design.json` and the label `final` in `grades.csv`:

| Page | Pair | "Ours" |
|---|---|---|
| 1 | Song 05 → Song 08 | S: full system with a pair model trained for 8,000 steps |
| 2, 3 | Song 03 → Song 02, Song 18 → Song 22 | F1: full system with a pair model (page 3 also has the earlier 8,000-step S as an extra clip) |
| 4 to 6 | Song 10 → Song 27, Song 17 → Song 19, Song 20 → Song 11 | F6: full system without a pair model |

- **Selection without listening**: for Ours, twelve renders are generated per pair and the gates and the quality predictor
  keep one (`11_selection`); the INP and PM clips are selected likewise among 24 renders. `make_excerpts.py` receives the
  selected render only (`renders.json`).
- **31 planned clips, 28 online.** When two clips of a page correlate at 0.94 or more (mel spectrogram over the
  transition), the one with the lower priority leaves: XF+ on pages 1 and 3 and CUT on page 5, each close to the XF of
  its page (0.967, 0.953, 0.949). Each listener hears 29 clips (28 + one played twice).

## How to run

`report_numbers.py` needs only the standard library (`fig4.png` and `fig5.png` are added if matplotlib is installed).
The rest needs the audio, the `rubberband` tool and the answers exported from the site. The clips, `key.json` and the
per-clip measures are not in this repository.

```bash
# the numbers of the report, from the repository root: reads results/14_listening_study/grades.csv, writes report_numbers.md next to it
python 14_listening_study/report_numbers.py
# the rest, from this folder
# 1. clips (song folders from 00_data, cut points from 10_choosing, selected renders from 11_selection)
python make_excerpts.py v2 --design study_design.json --songs ../work/songs --pairs ../work/pairs \
       --renders ../work/study/renders.json --out ../work/study/v2
python make_excerpts.py v3 --design study_design.json --songs ../work/songs --renders ../work/study/renders.json \
       --v2-key ../work/study/v2/key.json --style-change ../work/study/style_change.json \
       --out "$PWD/../work/study/v3" --avoid-names-from ../work/study/v2/excerpts   # absolute: excerpts.csv keeps this path
# 2. measures on the clips (optional; PY_MAIN, PY_MODELS: header of run_measures.sh; <judge code>: ../13_metrics/judge_adapter)
PY_MAIN=python3 ./run_measures.sh "$PWD/../work/study/v3/excerpts.csv" "$PWD/../work/study/v3" <reference songs> <judge code> <judge weights>   # absolute paths
# 3. analysis of the answers, then the anonymised grades
python analyse_answers.py answers.csv --key ../work/study/v3/key.json --measures ../work/study/v3/measures.json \
       --out ../results/14_listening_study/results_v3
python export_grades.py answers.csv --key ../work/study/v3/key.json --out ../results/14_listening_study/grades.csv
```

Two inputs are written by hand:
- `renders.json`: `{"<system>/<A>-<B>": {"file": <44.1 kHz audio>, "zone_in_render_s": [start, end]}}`, one entry per
  generated system (G, S, F1, F2, F6) and pair. Optional fields `passed`, `seed`, `choice_rule`, `detail` go into the key.
- `style_change.json`: `{"<group>": seconds}`: on the full-system render of each page, the instant where B's material
  enters. **This is the only value set by ear**; it places the moment where CUT, XF and XF+ switch to B.

## What we found

Thirteen external listeners finished the study; the two authors' grades are kept apart and never used. A fourteenth
answer, given at 17 s per clip (less than our shortest interlude, 28 s), is not in `grades.csv`; it changes no conclusion.
Differences are per listener, on the pages where both systems appear (`results/14_listening_study/report_numbers.md`).

| Comparison | Mean difference | Listeners + / − / = | one-sided Wilcoxon p (Holm) |
|---|---|---|---|
| H1: Ours − XF | +0.31 | 7 / 4 / 2 | 0.11 (0.34) |
| H2: Ours − INP | +1.08 | 13 / 0 / 0 | 0.0001 (0.0005) |
| H3: PM − XF | +0.26 | 7 / 4 / 2 | 0.20 (0.34) |
| H3: the earlier 8,000-step version of ours (page 3) − XF | +0.54 | 7 / 4 / 2 | 0.15 (0.34) |
| Ours − CUT (pages 4, 6; unplanned) | +1.50 | 11 / 1 / 1 | 0.001 |
| Ours − XF+ (pages 2, 4, 5, 6; unplanned) | −0.23 | 4 / 8 / 1 | 0.82 |

- Every listener grades Ours above INP; no difference is detected with either crossfade.
- Page by page, Ours beats XF clearly only on page 1 (+1.85, 12 / 0 / 1, p = 0.0002), one of the pairs we tuned on.
- Kendall's W between listeners: 0.13 to 0.55 per page. On the clip played twice, twelve listeners moved by one point at most, one by two.
- At the two junctions, the judge loosely tracks the listeners' mean grade within a page (about +0.5; exploratory).
- Limit: with thirteen listeners the per-page tests have little power.

The two result tables differ in one thing: `results_v3.md` is the analysis written beforehand, and its Holm values cover
the two H3 tests only; `report_numbers.md` holds the numbers of the report, with Holm over the four planned tests.
`comments_themes.md` counts the comments on our clips by theme. Columns of `grades.csv` (435 rows: 15 listeners × 29 clips):

| Column | Content |
|---|---|
| `listener`, `role` | `L01` to `L13` with role `external`; the two authors: `author`, `second_author` |
| `group`, `site_group`, `pair` | the page (1 to 6), its number on the study site (drawn at random), its two songs |
| `system`, `family`, `before_after` | letter of the study design; label of the analysis: `final` = Ours on that page, `S_2_december` = the earlier 8,000-step clip of page 3, otherwise the letter; `after` for `final`, `before` for `F2` and `S_2_december`, `reference` for the rest |
| `repeated`, `grade`, `heard_glitch`, `presentation_order` | 1 for the second presentation of the clip played twice; the grade (1 to 5); 1 if the box "I heard a defect or a cut" was ticked; rank of the clip in the listener's session (1 to 29) |
| `knew_songs`, `headphones`, `music_practice` | asked on each page: `both` / `one` / `none`; `headphones` / `speakers`; asked once: `amateur` / `none` |
