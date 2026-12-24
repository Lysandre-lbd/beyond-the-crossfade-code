# The full system with and without the pair model, at the same cut points

Four pairs of the listening study. On each pair the two versions share the exit from A, the arrival in B, the six
seeds and the selection rule; no render was chosen by listening. On pages 1 to 3 the version with the pair model is the
one of the study and the model was removed; on page 5 the version without is the one of the study and a model was
trained afterwards (8,000 steps). Grades: one of us, blind, one listening per page, 1 to 5.

| Page | Pair | Pair model (steps) | With: renders passing the gates | With: grade | Without: renders passing the gates | Without: grade | Crossfade of the page: grade | Resemblance of the two kept renders |
|---|---|---|---|---|---|---|---|---|
| 1 | song05 → song08 | 8,000 | 6 of 6 | 2 | 4 of 6 | 3 (marked) | 1 | 0.96 |
| 2 | song03 → song02 | 8,000 | 2 of 6 | 5 | 2 of 6 | 4 (marked) | 1 | 0.92 |
| 3 | song18 → song22 | 4,000 | 6 of 6 | 4 | 4 of 6 | 4 | 1 | 0.89 |
| 5 | song17 → song19 | 8,000 | 6 of 6 | 4 | 6 of 6 | 3 (marked) | 1 | 0.89 |
| all | | | **20 of 24** | **3.75** | **16 of 24** | **3.5** | 1.0 | |

- Resemblance: correlation of the mel spectrograms over the zone, between the kept render with the model and the kept
  render without (0.94 is the duplicate threshold of `11_selection`).
- Marked: the grader marked an instant on that clip, each time 0.3 to 0.6 s after the exit from A. No clip with the
  pair model was marked.
- The crossfade is the 8 s crossfade on pages 1 to 3 and the beat-aligned one on page 5.
- The model is ahead on two pairs, behind on one, level on one; each gap is one point. One grader, one listening,
  four pairs: this shows neither that the pair model is useless nor that it helps.
