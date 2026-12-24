# 13_zone_screening: can a measure discard a failed render?

Follow-up to `13_metrics`, not in the report. The *zone* is the stretch the full system generates between the exit from A
and the arrival in B. Can a measure computed on that zone throw away the failed renders, and which measure answers which defect?
We test it on clips one of us had graded, then on a *zone page*: a web page of 30 generated zones, each with 3 s of the
songs on either side, chosen by the measures and not by ear, that one of us (no external listener) answered clip by clip.
The answer is no: no measure passes the criterion, on the graded clips or on the page.

## Files

| File | What it does |
|---|---|
| `zone_gates.py` | the gates of the full system recomputed on the sound of a finished clip: entry jump, drop-out, exit jump, voice |
| `zone_discard.py` | the discard table and the per-defect table, from a table of classes and the measure files |
| `zone_page.py`, `zone_page.html` | the listening page (in French): choice of the 30 clips, predictions written before the listening, key |
| `zone_answers.py` | turns the answers to the page into classes for `zone_discard.py` |

The scripts import `common.py`, `demucs_stems.py` and `zone_common.py` from `13_metrics`.

**The criterion**, fixed before any computation (`zone_common.py`): a measure discards if its AUC between bad and good clips is
at least 0.75 on all clips and at least 0.70 inside a same pair, in the direction written beforehand. A row with fewer than
10 clips in a class is not read.

## How to run

From this folder, with the environments of `13_metrics/README.md` (`zone_page.py` also needs soundfile, pyloudnorm and ffmpeg).
The other measure files come from the `*_measure.py` scripts of `13_metrics`.

```bash
W=../../work/metrics_zone
python zone_gates.py   --clips my_clips.csv --out $W/measures [--stems $W/stems]
python zone_discard.py --classes my_classes.csv --measures $W/measures --out ../../results/extras/13_zone_screening
# the listening page
python zone_page.py build --candidates my_candidates.csv --out $W/page --key $W/page_key.json --predictions $W/page_predictions.json
python zone_answers.py --notes <export of the page>.csv --key $W/page_key.json --out $W/answers
python zone_discard.py --classes $W/answers/classes_page.csv --measures $W/page_measures --out $W/answers
```

The columns of the input tables are in the docstring of each script. `--notes` takes the CSV the page downloads when the
listener finishes (the listener's answers; not shipped). It is not one of the `zone_page_*.csv` result tables below.

## What we found

Tables: `results/extras/13_zone_screening/` (system letters: top `README.md`). `zone_discard.csv` and `zone_defects.csv` are on
the graded clips; the four `zone_page_*.csv` are on the page (`_discard` and `_defects` are the two tables `zone_discard.py`
writes, renamed; `_answers` and `_consistency` are shipped as they are: no script of the repository writes them).

- **On the 100 graded clips** (`zone_discard.csv`; 41 bad, 33 good): no measure passes. The closest are MuQ-Eval on the zone
  (AUC 0.76 on all clips, 0.67 within a pair) and the key distance at the arrival (0.74 / 0.70). The gates of the full system
  refuse 61 % of the bad clips and 33 % of the good ones (AUC 0.64): they stop audible accidents, they do not rank renders.
- **On the typed comments of one of us** (`zone_defects.csv`; 28 clips said to sound wrong against 115 good ones): the
  measures that were closest above are not close here. One defect has a measure that answers it, the drop-out: the drop-out gate
  gives 0.81 / 0.83 on 55 commented clips.
- **On the listening page** (`zone_page_*.csv`; 30 zones of `15_census`, 5 repeated without notice, heard once and in part):
  none of the 16 clips made with a pair model was judged wrong or broken, and 9 of the 14 clips made without one were. The classes
  announced by the measures sort weakly: 6 of the 10 clips announced bad were not judged wrong. Only 9 clips were judged
  wrong, under the 10 the criterion asks for, so no measure can be read as passing.
- The voice gate refused 5 clips, all judged wrong. The drop-out gate refused 9, and a drop-out was cited on none.

Nothing changed for the filter: in `11_selection` the gates decide first, and production quality only sorts the renders that pass.

## Limits

- One of us graded the clips, typed the comments and answered the page; 22 of the 30 page clips were also in a demonstration
  folder of the census, which that author may have heard before.
- The commented clips and the good ones do not come from the same listening pages, so a measure can recognise a period of the
  project and not a defect.
- The peak of the voice gate (`gate_voice_peak_db`) is not stable when no voice is found (two Demucs runs up to 20 dB apart);
  the duration above the gate, which decides, was the same in every run we compared.
