# 05_pair_model: design 3, a small model overfitted on the two songs

Design 3 of the report (section 3.2), and step 1 of the full system (section 3.3). An adapter of Stable Audio 3 is trained on two songs only, A and B, without their voices: the *pair model*. Alone, filling the gap of design 1, it is the system the report calls PM (key P in the pilot blind test, F2 in the listening study).

| File | What it does |
|---|---|
| `prepare_data.py` | drums + bass + other of each song, cut into 60 s chunks every 5 s, and one fixed text describing both songs (CPU) |
| `train_pair_model.py` | encodes the chunks, then trains a DoRA adapter (rank 16, medium model, learning rate 1e-4, seed 42) in three phases (GPU) |
| `interlude_mask.py` | the gap, the context and the loss weights of phases 2 and 3 |
| `make_masked_trainer.py` | builds the trainer of phases 2 and 3 from the installed port, by six text edits |

| Phase | Steps | What the model must do | Loss |
|---|---|---|---|
| 1 | 0 → 4,000 | generate a 60 s passage of either song | plain (the port's LoRA trainer, unchanged) |
| 2 | 4,000 → 6,000 | write a gap of 12 to 24 s between two real passages | the first and last 5 s of the gap count ×6 |
| 3 | 6,000 → 8,000 | the same, landing well | weights inside the gap 1, 1, 12, 32: the last 3 s count ×32 |

The *short model* of `11_selection` is phase 1 stopped at step 2,000.

## How to run

Needs the Stable Audio 3 MLX port (main README); `<sa3>` is its folder `optimized/mlx`. Training uses about 20 GB of memory and must run alone on the GPU.

```bash
python 05_pair_model/prepare_data.py work/songs song18 song22 work/pairs/song18-song22/05_pair_model/data
python 05_pair_model/train_pair_model.py encode <sa3> work/pairs/song18-song22/05_pair_model/data
# the short model (2,000 steps of phase 1, about 1 h 10 on an M-series Mac with 36 GB) ...
python 05_pair_model/train_pair_model.py train  <sa3> work/pairs/song18-song22/05_pair_model/data \
       work/pairs/song18-song22/05_pair_model/model song18-song22 --steps 2000 --phases 1
# ... or the three phases (8,000 steps, about 4 h 20)
python 05_pair_model/train_pair_model.py train  <sa3> work/pairs/song18-song22/05_pair_model/data \
       work/pairs/song18-song22/05_pair_model/model song18-song22
```

The path of the trained adapter is written in `<model dir>/model.txt`. To continue from a checkpoint: `--resume <ckpt.safetensors> --first-step N --start-phase 2|3`.

The pair model alone (PM) is rendered by the script of design 1 (`03_pretrained/README.md`, which also explains `--zone`):

```bash
python 03_pretrained/hole_repaint.py prepare  work/songs song18 song22 work/pairs/song18-song22/05_pair_model/render \
       --exit 97.353 --arrival 2.94 --zone 28.9 --seeds 1,2,3,4,5,6
python 03_pretrained/hole_repaint.py generate work/pairs/song18-song22/05_pair_model/render --sa3 <sa3> --model <adapter.safetensors>
python 03_pretrained/hole_repaint.py assemble work/songs song18 song22 work/pairs/song18-song22/05_pair_model/render --arm lora
```

The full system takes the same adapter with `06_full_system/run_pair.py generate … --model`.

## What we found

- **Knowing the pair is what counts.** On Song 03 → Song 02, one author's grades in one sitting: pair model 4.2, pretrained model 1.8, a *general* gap-filling adapter (1,266 clips by as many artists, 12,000 steps) 1.75 (development measurements, no table shipped).
- **The sound is right and the invented voice almost disappears**: the voice gate refuses 2 renders of 6 on one pair of the pilot blind test and none on the two others (pretrained model: 18 of 18).
- **Alone, it has no direction.** With silence as a guide, nothing tells the model when B's beat comes: the junction at the arrival is refused by its gate on 6 of 6 seeds for Song 03 → Song 02. This is what the skeleton of `06_full_system` gives.
- Pilot blind test: 3.17 out of 5; the other systems are in `extras/07_pilot_blind_test/README.md`.
- **How much training?** Song 18 → Song 22, same cut points and seeds in the full system:

  | | No pair model | 2,000 steps | 4,000 steps | 8,000 steps |
  |---|---|---|---|---|
  | Renders that pass the gates, of 18 | 5 | 17 | 18 | 14 |
  | Similarity between the renders of one exit | 0.82 to 0.89 | 0.87 to 0.92 | 0.92 | 0.97 to 0.98 |

  Above 0.94 two renders are heard as the same clip: the full training loses almost all variety between seeds.
  Table 4 of the report is `results/05_pair_model/training_length.csv`; it prints the middle of each range (column
  `similarity_between_seeds_middle`). The full system with and without the pair model at the same cut points is
  `results/05_pair_model/with_without_pair_model.md`.

## Limits

- One model per pair, about 4 h 20 of training with the three phases; `11_selection` reduces this cost (short model, or no model).
- The training-length table is shown on one pair only.
- Not every pair gains: on the two medley pairs of `results/10_choosing/skeleton_decides_not_seed.md`, pair models changed nothing (0 of 48 renders pass with or without them); there the skeleton is at fault (`10_choosing`).

Third-party tools and licences: see `NOTICE.md` (`make_masked_trainer.py` holds, as text, the 18 lines of the port's MIT-licensed trainer that it changes). No trained model is shipped: a pair model reproduces the two songs it was trained on.
