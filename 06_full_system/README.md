# 06_full_system: the full system, a skeleton of real stems repainted by the generator

Builds one transition A → B: steps 2 and 3 of the report's section 3.3. It combines the three designs of section 3.2. Alone, the pretrained generator (`03_pretrained`) invents and adds a voice; the real stems (`04_stems_only`) are faithful but every cut is heard; the pair model (`05_pair_model`) sounds like the two songs but does not lead from A to B on the beat. Here the real stems fix the structure, the generator only repaints it, and the real voices come back last, untouched.

## The three stages

1. **Skeleton** (CPU, deterministic): a montage of the real stems on the beat grid.
   - At the exit, A's bass and "other" stems stop on a natural tail; A's drums go on alone, bar-aligned and uncut.
   - The tempo moves from A's to B's by a geometric ramp; an exit is refused when the two tempos differ by more than 20 %.
   - The zone is 8 units (a unit is 0.5, 1, 2 or 4 bars of A, whichever is closest to 2 bars of B). Over the last 2, B's first bar (bass + other) is looped under A's drums; then B enters whole on its first beat.
   - The voices are set aside: the generator never receives a voice.
2. **Repaint** (GPU): Stable Audio 3 (medium) regenerates the zone in 8 denoising steps.
   - The *guide* is the skeleton, its level put on a straight line in dB from A's level to B's.
   - The *noise map* says, every 0.05 s, how much the generator may change the guide: 0.10 at the two edges, 0.80 in the middle, 0.65 falling to 0.30 over B's looped bar.
   - The text prompt moves from A's style to B's along the zone.
   - At steps 2, 4 and 6 the drums of the current estimate are replaced by the skeleton's real drums, so the beat cannot drift.
   - A pair model can be loaded as an adapter (arm `lora`); without it (arm `pre`) this is the full system without a pair model of `11_selection`.
3. **Assembly** (CPU): the repaint is put back on the level line, the real voices of A and B are laid back, and the clip is cut: 14 s of A, the interlude, 16 s of B. The gates and the duplicate check of `11_selection` then run on every render, and one render is kept per exit.

| File | What it does |
|---|---|
| `skeleton.py` | stage 1: the zone grid, A's drums and tails, B's looped bar, the checks; holds the settings |
| `guide.py` | the guide, the noise map, the prompts, one generation task per seed |
| `generate.py` | the repaint with Stable Audio 3 (adapted from the MLX port's inpainting sampler, MIT: see `NOTICE.md`) |
| `impose_drums.py` | replaces the drums of one estimate by the skeleton's (Demucs) |
| `assemble.py` | level line, real voices, final clip |
| `run_pair.py` | chains the three stages for one pair |

## How to run

The repaint needs Stable Audio 3 and its MLX port (Apple Silicon; main README, "Installation"); `<sa3>` is the folder `optimized/mlx` of that repository.

```bash
# 1. skeleton, guide and tasks at the cut points chosen by 10_choosing, six seeds per exit
python 06_full_system/run_pair.py prepare  work/songs song18 song22 work/pairs/song18-song22/06_full_system \
       --choice work/pairs/song18-song22/choice.json --seeds 6
# 2. the repaint, without a pair model ...
python 06_full_system/run_pair.py generate work/pairs/song18-song22/06_full_system --sa3 <sa3>
#    ... or with one
python 06_full_system/run_pair.py generate work/pairs/song18-song22/06_full_system --sa3 <sa3> --model "$(cat work/pairs/song18-song22/05_pair_model/model/model.txt)"
# 3. voices, gates, duplicates, the render kept
python 06_full_system/run_pair.py assemble work/songs work/pairs/song18-song22/06_full_system --arm pre --A song18 --B song22     # or --arm lora
```

The cut points can also be given by `--exit S --arrival S`, or left out: `prepare` then takes the arrival by the rule of `10_choosing` and up to three exits at ends of sung phrases of A, without the dry check of `10_choosing`. About a minute per render and 13 GB of memory on an M-series Mac with 36 GB.

Output, in the pair folder: `skeletons.json`, `places.json` and `tasks.json` (what was built, at which cut points, and the generation tasks); `raw_<arm>/` (the generator's output, one file per seed); `final_<arm>/` (the assembled clips); `results_<arm>.json` (per render: gates, duplicates, and the render kept per exit).

## What we found

The grades and marks below are those of one author in development; unless a file is named, they are development measurements with no table shipped.

- With the drums carried over the cut and the tonal stems ending on their tail, the instants one of us marked at the exit of A disappear on the pairs with good cut points. On such a pair the system is graded 4 to 5.
- A noise map that is low at the edges helps the gates: on the same skeleton, 6 of 6 renders passed against 1 of 6 with a flat map (55 % against 44 % over 102 generations in a larger run). The grades moved little (+0.14 point on 7 same-seed comparisons).
- The repaint erases what is added on top of the guide: a chord bed mixed into it is gone after a repaint at a noise level of 35 to 65 %. The guide decides the rhythm and the level, not the harmony.
- Whether the renders of a pair pass depends on the skeleton more than on the seed: `10_choosing/README.md`.
- Blind comparisons with the other designs: `extras/07_pilot_blind_test` (pilot) and `14_listening_study`.

## Limits

- **The arrival in B.** The level drops by 6 to 12 dB at B's first beat on several pairs, and one of us marked that instant. Three variants brought no gain: `appendix_B/12_arrival_in_b`.
- **The interlude does not travel.** The zone stays in A's sound, then B arrives: a link, not yet a place between the two songs.
- **It depends on the pair.** One author's grades went from 1.8 to 3.8 depending on the pair, and on some pairs no seed passes the gates. Seeds also give near-duplicates (similarity 0.82 to 0.98, highest with a fully trained pair model).
- **A rerun is not sample-identical.** The same seed run twice gives the same gate verdicts, duplicates and cut points, but not the same samples: the waveforms of two runs of the full system correlate at about 0.99 on our machine, and the predicted production quality moves by up to 0.02. Pretrained inpainting alone (`03_pretrained`) is reproduced to the sample.
