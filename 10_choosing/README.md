# 10_choosing: choose the pair and the cut points, check the skeleton before generating

For one pair A → B, this step picks the cut points (the *exit* in A, the *arrival* in B) by written rules, and checks the skeleton of each exit before any generation (step 4 of section 3.3 of the report). Nothing is generated and nothing is listened to. It gives `choice.json`: the cut points kept, and for each exit whether its skeleton already passes the gates.

The *skeleton* is the montage of real stems that the generator repaints, and the *guide* is the skeleton as given to the generator (`06_full_system`); a *gate* is an automatic check on a render (`11_selection`).

## Files

| File | What it does |
|---|---|
| `audio.py` | levels in dB, Rubber Band, limiter, storage precision |
| `song.py` | one song as the rules read it: stems, beat grid, bar starts, voice activity, optional lyrics and passages |
| `pair_ready.py` | tempo and 12-note profile of a song, the tier of a pair, the ranking of all pairs |
| `places.py` | the cut points: B's start, the arrival, the exits of A, the filters, the order |
| `dry_check.py` | the dry check of one (exit, arrival) |
| `choose.py` | the command line, the loop over the exits, `choice.json` |

The skeleton, the guide, the assembly and the gates are imported from `06_full_system` and `11_selection`.

## The rules

1. **The pair** (a check only, it never blocks a pair). Tempo is 60 / median beat interval; the note profile is the mean per-beat harmonic chroma of bass + other. Tier *strict*: tempos within 4 % (double and half count as the same) and profiles correlated at 0.60 or more. Tier *broad*: within 8 % and 0.45.
2. **The arrival in B.** The last bar start of B's intro that falls on a vocal silence, before B's first sung note and at most 10 s in; otherwise B's first beat.
3. **The exits of A.** Every end of a sung phrase after 40 s (with 40 s of A left), leaving at the first bar start where A's voice is silent (≤ −40 dB over 40 ms); at most 4 per third of A. Plus the end of A's bridge when the voice is off there. Removed: an exit inside a timestamped word, within ±1 s of a passage marked never to cut, or where the 9 bars around are not regular (±10 %). Order: exits where A's voice stays silent 8.5 s or more first (an 8 s crossfade there cuts no phrase), then the longest pause, then the earliest.
4. **The dry check of each exit, in that order.** Build the skeleton, write its guide, assemble the guide as if the generator had returned it, and run the gates without the invented-voice gate. *Feasible*: the skeleton can be built. *Clean guide*: no gate and no skeleton check fails on the guide. Stop at the first clean guide, then try at most 8 more exits until 2 are clean.
5. **What is kept.** At most 2 feasible exits, clean guides first. If no exit is feasible, the pair is written as infeasible: a failure of the rules, not a property of the songs.

## How to run

From the repository root, after `00_data` has written the song folders (CPU only; 1 to 4 minutes per exit tried in our runs):

```bash
python 10_choosing/choose.py --songs work/songs --rank-pairs                 # tier of every ordered pair → work/pairs/ready_pairs.json
python 10_choosing/choose.py --songs work/songs --pair song18-song22         # → work/pairs/song18-song22/choice.json
```

Inputs per song (`work/songs/<id>/`, see `CONVENTIONS.md`): the four stems, `beats.npz`, `song.json`. Optional files, each switching one rule on:
- `lyrics.json`: `{"words": [[word, start_s, end_s], ...]}`, no exit inside a word;
- `replayed.json`: `{"passages": [[start_s, end_s], ...]}`, passages never to cut;
- `bridge_end.json`: `{"downbeat_s": s, "voice_off": true}`;
- `grid.npz`, and `tempo` / `duration` in `song.json`: precomputed tables, used as they are.

Output, `work/pairs/<A>-<B>/choice.json` (abridged):

```json
{"a": "song18", "b": "song22", "exit_s": 97.353, "arrival_s": 2.94, "feasible": true,
 "exits":   [{"exit_s": 97.353, "feasible": true, "clean_guide": false, "gates_on_guide": ["drop to zero of 0.20 s (−20 dB under A)"], "...": "..."},
             {"exit_s": 93.547, "...": "..."}],
 "rules":   {"...": "..."},
 "checks":  {"pair": {"tempo_gap_pct": "...", "same_notes": "...", "tier": "strict"}, "exits_tried": 2, "exits_feasible": 2, "clean_guides": 0, "...": "..."},
 "candidates": [{"exit_s": 97.353, "pause_after_exit_s": 0.95, "kind": "...", "feasible": true, "clean_guide": false, "...": "..."}]}
```

`exit_s` is the first kept exit; `exits` lists every kept exit (later steps render one set per exit); `candidates` lists every exit tried, in order. "drop to zero" is the drop-out gate of `11_selection/gates.py`.

## What we found

- **Ready pairs are rare.** Of 552 ordered pairs of the 24 dance-floor songs, 6 are strict and 6 more broad. With 27 songs: 6 strict + 16 broad = 22 ready pairs of 702.
- **On the 12 pairs run in `15_census`**, 52 exits were tried, 50 were feasible and 20 kept. Only 4 had a clean guide, all on two pairs (Song 20 → Song 17, Song 17 → Song 28). Elsewhere every guide fails a gate, almost always a drop-out (A's drums alone leave silences between hits) or an entry jump.
- **A clean guide predicted passing renders every time it was tested**: 9 of 9 in a run of nine cut points (27/36 renders pass with a clean guide, 0/18 with a faulty one), and on the two pairs with clean guides of the census (`15_census/README.md`). The table is in `results/10_choosing/skeleton_decides_not_seed.md`.
- **The skeleton decides, not the seed.** The 12 seeds of one pair were a single render (similarity 0.96–0.98), and Song 08 as A failed on all 48 and all 78 renders for a reason already in the skeleton.

The 22 candidate pairs given to the census (`15_census`) are not the 22 ready pairs above: the 12 that were run hold 8 ready pairs and 4 hard ones.

## Limits

- A faulty guide does not always predict failure: in the census Song 05 → Song 08 and Song 10 → Song 18 have faulty guides and pass 6/6.
- The tier does not guarantee cut points: 10 candidate pairs of the census had no feasible exit, and ready pairs like Song 24 → Song 27 had only faulty guides.
- Clean guides were found almost only when leaving Song 20 or Song 17 (41 exits of 56 in one series of dry checks; 0 of 59 for eight other pairs): the limit is the skeleton, not the choice of the cut points.
