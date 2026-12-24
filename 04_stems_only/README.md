# 04_stems_only: design 2, real stems only (the dead end)

Design 2 of the report (section 3.2): an interlude built from real sound alone. Nothing is generated and no effect is added. The engine (`stems_only.py`) takes the separated stems of A and B (`00_data`) and glues them bar by bar on the beat grid; `render_forms.py` is its command line.

| Form (key) | What plays in the interlude, before B from its 0 s |
|---|---|
| 1 (`F1`), crossed section | A's drums keep going, with B's intro (bass and "other") over them, for 8 bars (4 if B's intro is short). |
| 2 (`F2`), break | Only A's drums, for 4 bars (2 if a bar of A is longer than 2.5 s), ending on A's drum fill before a chorus if it has one. |
| 3 (`F3`), question and answer | A's drums for 6 bars. A's and B's bass and "other" take turns: 2 bars of A, 2 of B, 1 of A, 1 of B. |
| 4 (`F4`), false start | B's first 2 bars, without the voice, then 2 bars of A's drums and bass. |

The keys are local to this folder: F1, F2 and F6 in `14_listening_study` name other things.

Rules common to the four forms:

- The tempo glides beat by beat from A's to B's; each piece of stem is time-mapped onto that grid (Rubber Band R3, pitch kept).
- Each edit gets a 3 ms anti-click and nothing else: no fade, no filter.
- B's first downbeat falls on the last edit.
- A level jump above 3 dB at an edit is brought back to 2.5 dB by a constant gain (B's first downbeat is exempt).
- The exit from A is a downbeat on a phrase boundary, where A's sung phrase is over and A's drums are present in the 6 bars that follow.

At each edit the step measures five edit rules (on a phrase boundary, one thing changes at a time, no tempo jump, no ramp, no level jump; they are not the cut-point rules of `02_baselines`). Four hard gates apply to the final audio: a drop-out of 0.15 s or more (20 dB below A), a voice cut at the exit, two drum kits at once, a level jump above 3 dB.

## How to run

Prepare both songs with `00_data`, `sections.json` included (optional All-In-One step). Needs the `rubberband` command-line program (Rubber Band 4) on the `PATH`. CPU only, about 10 s per form. From this folder:

```
python render_forms.py <A> <B> --exit-s <seconds>      # one exit or several
python render_forms.py <A> <B>                         # the exit of work/pairs/<A>-<B>/choice.json (10_choosing), moved to the nearest valid exit
```

Output: `work/pairs/<A>-<B>/04_stems_only/<form>_exit<t>.flac` and `report.json` (the plan of each form, the gains, every edit, the rules, the gates). With no `--exit-s` and no `choice.json`, the script lists the valid exits of A and stops.

## What we found

One of us graded 18 renders on 6 listening pages (four pairs) and marked every moment that sounded wrong. The numbers below are development measurements; no table is shipped.

- **47 of the 48 marks fall within 0.25 s of one of our edits**, and 47 of the 53 edits received a mark: nearly every edit is heard.
- Mean grades (from 1 to 5): form 1 2.2, form 2 1.8, form 3 1.0, form 4 1.0. The generated reference renders on the same pages got 5 and 3.
- **B's first downbeat is the main problem**: 17 of the 19 heard were marked. Landing at B's 0 s, where the intro often has no bass, removes the low end all at once.
- What changes at an edit matters more than any measure of it: when one layer changes, 16 of 33 edits are marked abrupt or dry; when everything changes, 16 of 17 (Fisher p = 0.002). No signal measure at the edits (level jump, timbre distance, chroma correlation) separates the acceptable edits from the abrupt ones.
- Repainting these forms lightly with the pair model did not save them (form 1: 3 against 2; form 2: 1 on all 5 renders).

What we kept: the plan (which stem of which song plays in which bar). The full system (`06_full_system`) starts from such a plan of real stems and lets the pair model repaint it, so the edits are no longer edits. B's first downbeat is taken up in `appendix_B/12_arrival_in_b`.

## Limits

- One author; on a retest a few hours later the marks stayed in the same places (33 of 35 edits) but only 19 of 35 kept their type.
- Some exits are impossible: of the 32 renders we built, 5 were refused by the drop-out gate (Song 03's drums stop at times; Song 17 sings almost all the time).
