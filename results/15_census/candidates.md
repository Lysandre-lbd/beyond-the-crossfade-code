# The 22 candidate pairs

The list was fixed before any generation. For 10 pairs the cut-point rules found no admissible cut point; the other 12 were run (`census.md`).

## The 12 pairs that were run

| Pair | Exits tried | Exits feasible | Exit(s) in A (s) | Arrival in B (s) | Pair model | Full system, renders passing | INP, renders passing |
|---|---|---|---|---|---|---|---|
| Song 18 → Song 22 | 2 | 2 | 97.4, 93.5 | 2.9 | yes | 5/6 | 0/6 |
| Song 24 → Song 27 | 3 | 3 | 65.8, 96.3 | 6.8 | yes | 0/6 | 2/6 |
| Song 20 → Song 17 | 2 | 2 | 167.0, 73.3 | 4.3 | no | 5/6 | 1/6 |
| Song 17 → Song 28 | 4 | 4 | 231.4, 164.9 | 9.2 | no | 6/6 | 0/6 |
| Song 28 → Song 20 | 1 | 1 | 101.6 | 7.7 | no | 1/6 | 0/6 |
| Song 10 → Song 24 | 10 | 10 | 83.3, 201.0 | 0.7 | no | 0/6 | 0/6 |
| Song 25 → Song 29 | 1 | 1 | 156.0 | 7.6 | no | 0/6 | 0/6 |
| Song 16 → Song 04 | 3 | 1 | 91.5 | 9.3 | no | 0/6 | 0/6 |
| Song 03 → Song 02 | 11 | 11 | 115.1, 220.0 | 7.2 | yes | 3/6 | 0/6 |
| Song 05 → Song 08 | 1 | 1 | 252.0 | 9.4 | yes | 6/6 | 0/6 |
| Song 08 → Song 14 | 4 | 4 | 120.1, 57.8 | 1.2 | no | 0/6 | 0/6 |
| Song 10 → Song 18 | 10 | 10 | 83.3, 201.0 | 0.2 | no | 6/6 | 0/6 |

## The 10 pairs with no admissible cut point

| Pair | Exits tried | Reason |
|---|---|---|
| Song 04 → Song 16 | 0 | no candidate exit in A (no end of sung phrase followed by a pause on a phrase boundary) |
| Song 07 → Song 30 | 2 | tempo ramp from A to B above 20 % (-26.2 % and -26.4 %) |
| Song 15 → Song 27 | 0 | no candidate exit in A (no end of sung phrase followed by a pause on a phrase boundary) |
| Song 21 → Song 19 | 1 | tempo ramp from A to B above 20 % (-20.1 %) |
| Song 27 → Song 15 | 4 | no vocal silence in B at the arrival point |
| Song 27 → Song 24 | 4 | A's drums have no 4-bar passage without a break |
| Song 28 → Song 29 | 1 | tempo ramp from A to B above 20 % (+22.0 %) |
| Song 29 → Song 25 | 1 | the repaint would end 0.22 s inside a passage of B that must not be cut |
| Song 29 → Song 30 | 1 | a 1.20 s drop-out in the skeleton |
| Song 30 → Song 07 | 1 | tempo ramp from A to B above 20 % (+40.9 %) |

Two more pairs had cut points and were set aside before any generation, as the same two songs as a run pair in the other order (Song 17 → Song 20 and Song 22 → Song 18); they are not among the 22.
