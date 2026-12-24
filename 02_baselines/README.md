# 02_baselines: hard cut, 8 s crossfade, beat-aligned crossfade

Renders the three references of the report (section 4.1) at exactly the same cut points as our systems (`choice.json`, written by `10_choosing`), so that a listener compares transitions and not cut points. In the listening study the three references are built by `14_listening_study/reference_transitions.py` and switch to B at an instant set by ear (`14_listening_study/README.md`). One file, `baselines.py`: deterministic, CPU only, no model.

| Clip | Definition |
|---|---|
| **CUT** (C), hard cut | A plays until the exit, B starts at the arrival. Only a 5 ms linear fade at the junction, against the click. |
| **XF** (X), 8 s crossfade | A goes on after the exit and fades out over 8 s (cosine); B starts at the arrival and fades in over 8 s (sine): equal power. No beat matching, no filter. |
| **XF+** (Xplus), beat-aligned crossfade | 16 beats of A from the exit and 16 beats of B from the arrival are stretched with Rubber Band onto one grid whose period moves from A's tempo to B's (above a 10 % tempo gap, nothing is stretched). Three bands (Butterworth, 200 Hz and 2,500 Hz): B's highs come in over the first half, the mids cross over the whole length, the lows are swapped in the middle over one beat, A's highs leave over the second half. |

XF+ is what the "AI transitions" of streaming apps do: beat matching, band-wise fades, bass swap. Each clip holds 8 s of A before the exit, the transition, and 8 s of B after it. The source is the song rebuilt as the sum of its four stems, as for every other system. A clip whose peak exceeds −1 dBFS is scaled down to it.

## How to run

```bash
python 02_baselines/baselines.py --songs work/songs --pairs work/pairs --pair song18-song22
```

Needs `work/pairs/<A>-<B>/choice.json` and the two song folders. A few seconds per pair; `--pair` may be repeated. Writes `work/pairs/<A>-<B>/02_baselines/{C,X,Xplus}_s<k>.wav`, one set per exit kept, and `baselines.json`.

`baselines.json` gives, for each clip, five of the cut-point rules of `10_choosing` (the keys start with the rule number; no rule is written under the number 4):

| Rule | What it says | How it is filled |
|---|---|---|
| 1 | the exit is a phrase end on a downbeat | true by construction of the cut points |
| 2 | the arrival is within B's first 10 s and cuts no word | true by construction; the seconds of B's start that are not played are also written |
| 3 | the cut points are outside the most-replayed passages | true by construction |
| 5 | no stretch above 10 % | measured (only XF+ stretches) |
| 6 | no phrase of A is cut, and B's voice is never under A's | measured on the overlap of XF and XF+; true for CUT |

## What we found

- XF+ is still a crossfade: it keeps both recordings and only overlaps them. In the listening study no difference is detected between it and our system (`14_listening_study`).
- An 8 s crossfade cuts A's next phrase when A's voice resumes less than 8 s after the exit. `10_choosing` therefore ranks first the exits where A stays silent 8.5 s, and rule 6 is measured for every clip.
