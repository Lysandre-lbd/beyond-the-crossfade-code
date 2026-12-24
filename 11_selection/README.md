# 11_selection: keep one render with nobody listening, and pay less per pair

This step replaces our ears in the choice of a render (step 4 of section 3.3 of the report): four automatic gates remove the broken renders, a threshold removes the duplicates, and a rule fixed before listening keeps one render per system. It also measures two cheaper ways to generate: a short pair model, and no pair model at all.

## Files

| File | What it does |
|---|---|
| `gates.py` | the four gates, the invented-voice detector, the zone spectrogram and its correlation, the duplicate threshold |
| `duplicates.py` | duplicates among the seeds of one system at one exit |
| `candidates.py` | the cut around the zone and the clip table for Audiobox |
| `choose_render.py` | the choice rule and its tie-breaks |

## The rules

The *zone* is the generated stretch of a clip, between the real A and the real B.

1. **The gates** (`gates.py`), on an assembled render:
   - entry jump: the level of the zone's first second is within 1 dB of the second before;
   - no drop-out: the level never stays 0.15 s or more at 20 dB under A's level, from just before the zone to B's first beat (the drop-out gate; its message in the result files reads "drop to zero", its length is the field `hole_s`);
   - exit jump: the level jump at the end of the zone is within 1.5 dB of what the real B does at the same instant;
   - no invented voice: after separation with Demucs, the zone never holds 1 s or more of voice within 15 dB of the mix.
2. **The duplicates** (`duplicates.py`, and `gates.py` for the full system). A render is a duplicate when the log-mel spectrogram of its zone correlates at 0.94 or more with the zone of an earlier seed of the same system at the same exit.
3. **The measure** (`candidates.py`, then `13_metrics/audiobox_measure.py`). Each render is cut around its zone (8 s of A, the zone, 8 s of B) and Audiobox Aesthetics gives its production quality (PQ) on the zone.
4. **The choice** (`choose_render.py`). Among the seeds that pass and are not duplicates, the highest PQ. If every passing seed is a duplicate, they stay in. If no seed passes, the least bad one is kept and flagged "no seed passes": a failing system is never hidden.

The two cheaper ways to generate are the same steps called differently:
- the short model: `05_pair_model/train_pair_model.py train … --steps 2000 --phases 1` (about 1 h 10, against about 4 h 20 for the 8,000 steps in three phases);
- the full system without a pair model: `06_full_system/run_pair.py generate …` without `--model`.

## How to run

```bash
# gates and duplicates are computed when a step assembles its renders:
python 06_full_system/run_pair.py assemble work/songs work/pairs/song18-song22/06_full_system --arm pre --A song18 --B song22
#   → results_pre.json: per render "passes", "failed", "hole_s", "entry_jump_db", "duplicate_of"
# production quality on the zone (environment with audiobox_aesthetics, see 13_metrics):
python 11_selection/candidates.py --records work/census/records.json --out work/census/candidates
python 13_metrics/audiobox_measure.py --clips work/census/candidates/candidates.csv --out work/census/measures
# the choice among the seeds of one system at one exit:
python 11_selection/choose_render.py work/pairs/song18-song22/06_full_system/results_pre.json --out kept.json
```

- `candidates.py` reads the output of `15_census/collect.py`: `{"records": {<pair>: {<system>: [render, …]}}}`.
- `choose_render.py` takes the renders of one system at one exit, as a list or under the key `renders`; `results_<arm>.json` can be given as it is when its pair folder holds one exit. A render without `pq_zone` is ranked last in its group.
- For a whole run, `15_census/census.py` applies the same ranking.

## What we found

- **The short model is enough on the pair where it was measured** (Song 18 → Song 22, 3 exits × 6 seeds): the training-length table is in `05_pair_model/README.md` and `results/05_pair_model/training_length.csv`.

- **Without a pair model the full system still passes on ready pairs**: 5 of 18, 7 of 18, 3 of 18 and 0 of 6 on four pairs chosen by `10_choosing` (15 of 60; development measurements, no table shipped). The census numbers are in `15_census`.
- **A fully trained model makes duplicates**: its six seeds are one clip (same table); in the census, 4 of 6 and 5 of 6 renders are duplicates on two pairs with a full model.
- **The gates predicted well.** The seven predictions written about them before generating the clips of the listening study (`14_listening_study`) were all right, and the study's clips were chosen by this rule, not by us.
- **PQ sorts a little, inside one pair**: it correlates at +0.41 with the grades within a pair (`13_metrics`). No measure does better, and none replaces listening.

## Limits

- **Passing is not sounding good.** A render that passes can be graded 1. The thresholds were set on few pairs.
- **The gates cannot fix a skeleton.** When a pair fails for the same reason on its six seeds, the cut points or the skeleton must change (`10_choosing`).
- **The short model was measured on one pair**: "2,000 steps are enough" is shown for Song 18 → Song 22 only.
