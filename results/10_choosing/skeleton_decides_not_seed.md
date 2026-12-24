# The skeleton decides, not the seed

The skeleton is the montage of real stems that the generator repaints. It is fixed before any generation. Each row is one series of renders. The rows show that whether a pair's renders pass the automatic gates is mostly known from the skeleton, and that changing the seed rarely changes the answer.

| Series | What was fixed before generating | Renders | What happened |
|---|---|---|---|
| Many seeds with Song 08 as A | Song 08 as A: in the first second of the zone the skeleton drops 2.4 to 3.2 dB, against 1.2 to 1.4 dB for the real Song 08, the same for every seed and every setting tried | 48 (Song 08 → Song 14) and 78 (Song 08 → Song 09) | 0 of 48 and 0 of 78 pass the gates; almost all fail on the entry level jump |
| The medley's own pairs | The two medley pairs: the failures fall at instants fixed before generating (the exit, the level line, the repeated bar) | 48 | 0 of 48 pass. Neither the seed nor the pair model changes anything: the entry jump is the same on the 12 renders of one pair within 0.3 dB, and the drop-outs fall at the same instants in 36 renders of 36 |
| Same run, one pair | One pair, 12 seeds | 12 | The 12 renders are a single render: 0.96 to 0.98 similarity between them, above the 0.94 duplicate threshold |
| The guide-first rule | Rule written before generating: generate only where the un-generated guide passes the gates | 54 | The prediction is right 9 times out of 9 towards Song 28: 27 of 36 renders pass with a clean guide, 0 of 18 with a faulty guide |
| The guide-first run, dry checks only | Guides at every possible exit of the ready pairs | — | Clean only when leaving Song 20 or Song 17 (41 exits of 56); for eight other pairs 0 of 59 |
| The clips of the listening study (11 arms × 6 seeds; an arm is one system on one pair) | Gate predictions written from the dry check of each guide, before generating | 66 | The seven predictions on the gates are right (7 of 7) |
| The twelve-pair census | 12 pairs, no one in the loop, cut points chosen by the rules of `10_choosing` | 72 (full system) | The two pairs with clean guides pass 5/6 and 6/6, against a median of 0.5/6 for the others. Of the 5 pairs where the full system fails, 4 fail for the same reason on their 6 renders, which points at the skeleton and not at the generation (the fifth, Song 08 → Song 14, has mixed causes: `15_census`) |

What the table does not say:

- A faulty guide does not always mean failing renders. In the census, Song 05 → Song 08 and Song 10 → Song 18 have faulty guides (entry jump of −1.3 and −1.3/−1.2 dB) and still pass 6/6. A clean guide predicted passing every time it was tested; a faulty guide predicted failing in the guide-first run (0 of 18) but not always in the census.
- Passing the gates is not sounding good.
- The seed does matter for the grader in one documented case: the same file was graded 5 then 3 depending on the page, which is a grading effect, not a generation effect.
- "The seed changes almost nothing" is our summary of the rows above; no single file measures it across all pairs.
