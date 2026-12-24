# 07_pilot_blind_test: the pilot blind test of the presentation

The small blind test we ran for our presentation: the two of us graded four systems on three pairs without knowing which clip was which. It is not in the report, where the listening study with thirteen external listeners (`14_listening_study`) replaces it. The pilot grades are stated in this file only.

Four systems on the same three pairs, with the same exit, arrival and zone length: XF, an 8 s crossfade (X); INP, the pretrained model alone (G, `03_pretrained`); PM, the pair model alone (P, `05_pair_model`); Ours, the full system (S, `06_full_system`). Within a pair the clips have the same length and loudness. They get random names and a different order per listener, and the key is written before anyone listens. Each clip gets a grade from 1 to 5 and marks where something sounds wrong; three clips are repeated to check consistency.

| File | What it does |
|---|---|
| `blind_test.example.json` | the three pairs with the cut points we used (set by hand, before the rules of `10_choosing`); the render paths are placeholders |
| `make_clips.py` | cuts the four clips of each pair (X is built here from the stems), then aligns their loudness (`--level`) |
| `make_pages.py` | draws the random names, the repeats and the two orders; writes the key and one page per listener |
| `page_template.html` | the listening page: plays a clip, takes a grade and marks, exports a CSV |
| `judge_on_clips.py` | the judge (`07_blind_test/judge_windows.py`) and the change of timbre on the 12 clips |
| `analyze_ratings.py` | the result tables: grades per system and per pair, agreement, repeats, the judge on the same clips |

Shipped in `results/extras/07_pilot_blind_test/`: the key, the two listeners' exports (`L01.csv`, `L02.csv`) and the tables. No audio.

## How to run

From the repository root, with the songs prepared by `00_data` and renders of `03_pretrained`, `05_pair_model` and `06_full_system`:

```bash
python extras/07_pilot_blind_test/make_clips.py --config extras/07_pilot_blind_test/blind_test.example.json --songs work/songs --out work/blind_test/clips
python extras/07_pilot_blind_test/make_clips.py --config extras/07_pilot_blind_test/blind_test.example.json --out work/blind_test/clips --level
python extras/07_pilot_blind_test/make_pages.py --clips work/blind_test/clips --out work/blind_test/pages --key work/blind_test/key.json
#   ... each listener opens work/blind_test/pages/listener<n>.html, grades, clicks Export ...
python extras/07_pilot_blind_test/judge_on_clips.py --clips work/blind_test/clips --weights <judge checkpoint> --codes work/judge_codes \
       --curves work/sound_curves --out results/extras/07_pilot_blind_test/judge_on_clips.json
python extras/07_pilot_blind_test/analyze_ratings.py --ratings listener1.csv listener2.csv --key work/blind_test/key.json \
       --judge results/extras/07_pilot_blind_test/judge_on_clips.json --out results/extras/07_pilot_blind_test
```

The pilot's own crossfades were cut on the beat grid refined on the drums. To get them again, store that grid once in each song's `beats.npz`, then add `--beats-key refined_beats` to the first command:

```bash
python - <song> <song> … <<'EOF'
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "10_choosing")
from song import load_song

for song_id in sys.argv[1:]:
    f = Path("work/songs") / song_id / "beats.npz"
    np.savez(f, **dict(np.load(f)), refined_beats=load_song(f.parent).beats)   # the arrays already there are kept
EOF
```

The tables can be recomputed from the shipped files alone:

```bash
python extras/07_pilot_blind_test/analyze_ratings.py --ratings results/extras/07_pilot_blind_test/L01.csv results/extras/07_pilot_blind_test/L02.csv \
       --key results/extras/07_pilot_blind_test/key.json --judge results/extras/07_pilot_blind_test/judge_on_clips.json --out work/blind_test/tables
```

For other songs: edit the constant `PAIRS` at the top of `make_pages.py` and `analyze_ratings.py` (same names as the keys of `pairs` in the config), and give real render paths in the config. G and P are the files written by `03_pretrained/hole_repaint.py assemble` (`final_pre/s<seed>.wav`, `final_lora/s<seed>.wav`; zone at 16 s); S is a clip of `06_full_system` (`final_<arm>/<A>-<B>_sk<k>_s<seed>.flac`; zone at 14 s). `make_clips.py` adds no fade-out to S, because our S files already ended with one.

## What we found

12 clips plus 3 repeats; two listeners, the two of us.

| System | Listener 1 | Listener 2 | Mean |
|---|---|---|---|
| X, crossfade | 1.00 | 2.67 | **1.83** |
| G, pretrained model alone | 2.33 | 1.33 | **1.83** |
| P, pair model alone | 3.00 | 3.33 | **3.17** |
| S, full system | 3.67 | 4.00 | **3.83** |

- Both listeners put the two systems that know the songs first. The full system is never below the crossfade (4 times above, 2 ties), but it does not win on every pair: on Song 03 → Song 02, P gets 4.5 and S 3.5 (`results/extras/07_pilot_blind_test/blind_test_results.md`).
- Spearman between the two listeners on the 12 clips: 0.41. On the repeats, 5 of 6 grades were identical. The means leave the repeats out.

## Limits

- 2 listeners who are the authors, 3 pairs, 12 clips: an ordering both share, not significance.
- The clip length differs between pairs (52.8 s to 65.5 s), never between the systems of a pair.
- The listening study did not confirm the gap to the crossfade: there, no difference is detected between our system and the crossfades.
