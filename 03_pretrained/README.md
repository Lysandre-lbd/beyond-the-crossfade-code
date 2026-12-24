# 03_pretrained: design 1, the pretrained generator fills the gap

Design 1 of the report (section 3.2), the system it calls INP (key G in tables and files): Stable Audio 3, as published, writes the music between A and B.

- **Guide**: 16 s of the real A up to the exit, silence over the *gap* (what the generator writes), 16 s of the real B from the arrival. The text describes the two songs (genre and instruments).
- **Assembly**: the real A and B stay untouched, the generated gap goes between them with a 5 ms fade at each junction. The gap gets one constant gain only if its level is more than 1.5 dB from the mean level of A and B around it.
- **Three gates**, no listening: no drop-out of 0.15 s or more (the drop-out gate; its message in the result files reads "drop to zero"); at each junction, a level jump at most 3 dB away from the jump the song itself makes there; no invented voice in the gap (Demucs).

With `--model <adapter>` the same code renders the pair model alone (PM, `05_pair_model`).

| `hole_repaint.py` | What it does |
|---|---|
| `prepare` | writes `guides/`, `tasks.json` and `place.json` (the cut points and the levels around them) |
| `generate` | runs the generator on every task (GPU), into `raw_pre/` |
| `assemble` | puts each generated gap between the real A and B, applies the gates; writes `final_pre/` and `results_pre.json` |

## How to run

Needs the Stable Audio 3 MLX port (main README); `<sa3>` is its folder `optimized/mlx`. About a minute per render.

```bash
python 03_pretrained/hole_repaint.py prepare  work/songs song18 song22 work/pairs/song18-song22/03_pretrained \
       --exit 97.353 --arrival 2.94 --zone 28.9 --seeds 1,2,3,4,5,6
python 03_pretrained/hole_repaint.py generate work/pairs/song18-song22/03_pretrained --sa3 <sa3>
python 03_pretrained/hole_repaint.py assemble work/songs song18 song22 work/pairs/song18-song22/03_pretrained --arm pre
```

`--exit` and `--arrival` are the cut points (seconds in A and in B; `10_choosing` writes them in `choice.json`). `--zone` is the length of the gap in seconds; any length runs. In the listening study and the census it was the full system's length at the same cut points: `zone_s` in the `tasks.json` that `06_full_system/run_pair.py prepare` writes.

## What we found

- **It imitates what it hears, voice included.** With a voice in the context it invents a voice in 6 renders of 6 (on 77 % of the zone on average); with the same context without the voices, in none of 6 (Song 05 → Song 08; development measurements, no table shipped).
- **It never heads for B.** The gap is filled with music in the style of what precedes; the junction with B is a new start. The only handles are the text and the seed.
- **The sound itself is clean**: Audiobox PQ on the generated part close to the full system's (Song 18 → Song 22, 6 renders each: median 7.95 against 8.23; `13_metrics`).
- Its grades: `extras/07_pilot_blind_test/README.md` (pilot blind test) and `14_listening_study` (thirteen external listeners).
- With nobody in the loop, on 12 pairs: `15_census/README.md`, which counts its renders that pass and those refused for an invented voice.

Next: `04_stems_only` and `05_pair_model`.

Third-party tools and licences: see `NOTICE.md`. No generated clip is shipped.
