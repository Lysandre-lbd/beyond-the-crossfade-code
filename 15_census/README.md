# 15_census: the chain with nobody in the loop, on 12 pairs

The census (section 4.4 of the report, RQ3) runs the whole chain with no listening and no hand-picking: cut points (`10_choosing`), a plan written before any render, generation with three systems, the automatic gates and the duplicate rule (`11_selection`), then a ranking by Audiobox production quality (PQ).

**Unattended, 7 of 22 pairs pass every gate.** Of 22 candidate pairs, 10 have no admissible cut point; the other 12 were run, and on 7 of them the full system gives at least one render that passes every gate (**M** in the files). The 22 pairs, one by one: `results/15_census/candidates.md`; the 12 that ran: `results/15_census/census.md`.

Three systems are rendered (letters: top `README.md`; F = full system in the census files): the full system (`06_full_system`), with the pair's model where one exists; PM (`05_pair_model`), on the 4 pairs that have a model; INP (`03_pretrained`).

The full system is checked by the four gates of `11_selection`; INP and PM by the three gates of `03_pretrained/hole_repaint.py`. The baselines of `02_baselines` are rendered at every exit too.

## Files

| File | What it does |
|---|---|
| `plan.py` | The plan: for each pair, up to two feasible exits (clean guides first), the arrival, the model and the seeds of every system. |
| `collect.py` | One record per render (seed, zone, gates, drop-out, entry jump, duplicate, PQ), read from what the generation steps wrote. |
| `census.py` | The census table, M, and a list of picks for a demonstration folder (no audio is copied). |
| `run_census.py` | The driver. It generates nothing itself: it calls the other step folders (`STEP_COMMANDS` at its top). |
| `config.example.json` | The 12 pairs of the census in plan order, with category, styles and model placeholders. |

## How to run

From the repository root, on Apple Silicon with the Stable Audio 3 MLX port (generation needs the GPU). `--dry-run` prints every command without running anything:

```
python 15_census/run_census.py --pairs-file 15_census/config.example.json --songs work/songs --sa3 <Stable Audio 3 MLX port> --dry-run
python 15_census/run_census.py --pairs-file 15_census/config.example.json --songs work/songs --sa3 <Stable Audio 3 MLX port> \
       --audiobox-python <python with audiobox_aesthetics>
```

`--audiobox-python` is the Python of the audio-models environment (`13_metrics/README.md`).

`config.example.json` needs the 17 project songs of its 12 pairs in `work/songs`; its model paths (`work/models/…`) are placeholders. For your own songs, write a pairs file of the same shape:

```
{"pairs": [{"key": "first-second", "category": "own songs", "styles": "", "pair_model": null, "final_model": null}]}
```

- `key` is `<A>-<B>`: the ids of the two songs in `work/songs`, in order.
- `category` and `styles` are free text, copied into the plan.
- `pair_model` (optional) is the path that `05_pair_model/train_pair_model.py` writes in `<model dir>/model.txt`. With it, the full system uses the model and PM is rendered too.
- `final_model` (optional) is the model of the full system when it is not `pair_model`.

The position of a pair in the file enters its seeds. `plan.py` stops on a pair with no feasible exit: take such a pair out of the file.

To recompute the census from renders that already exist:

```
python 15_census/plan.py --pairs 15_census/config.example.json --places work/pairs --songs work/songs --out work/census/plan.json
python 15_census/collect.py --plan work/census/plan.json --f-results 'work/pairs/{key}/06_full_system/s{k}/results_{arm}.json' \
       --gp-results 'work/pairs/{key}/{system_dir}/s{k}/results_{arm}.json' --out work/census/records.json
python 11_selection/candidates.py --records work/census/records.json --out work/census/candidates
python 13_metrics/audiobox_measure.py --clips work/census/candidates/candidates.csv --out work/census/measures   # Audiobox environment
python 15_census/collect.py ... --audiobox work/census/measures/audiobox.json --out work/census/records.json
python 15_census/census.py --plan work/census/plan.json --records work/census/records.json --out-dir work/census
```

## What we found

The 22 candidate pairs were fixed with the plan, before any render. The 12 that ran use 17 songs (4 pairs with a pair model, 8 without): 72 renders of the full system, 24 of PM and 72 of INP.

| Pairs with at least one render that passes every gate | Value |
|---|---|
| Full system (M) | **7 of 12** (3 of 4 with a pair model, 4 of 8 without) |
| INP | 2 of 12 |
| PM | 3 of 4 |

- Full table: `results/15_census/census.md` (the script writes "passes its checks" for "passes every gate").
- Every pair examined: `results/15_census/candidate_pairs.csv`, 24 rows. 12 were run, 10 have no admissible cut point (with the reason), and 2 had cut points but were set aside before any generation, as the same two songs as a pair already run, in the other order; they are not counted among the 22.
- In 4 of the 5 pairs where the full system fails, all 6 renders fail for the same reason, already in the skeleton: a drop-out of 0.27–0.40 s on three pairs, an entry jump of −1.2 to −1.5 dB (threshold 1 dB) on one.
- INP is refused mostly because it invents a voice: 59 of 72 renders.
- Clean guides predicted passing renders: 5 of 6 and 6 of 6, against a median of 0.5 of 6 for the other pairs.

## Limits

- Passing every gate is not sounding good: nobody listened to these renders.
- The 10 candidate pairs with no admissible cut point are failures of the rules, counted as such.
- The prediction written before the run was M ≥ 8; M came out at 7.
