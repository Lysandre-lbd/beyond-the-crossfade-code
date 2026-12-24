# Listening study: the numbers of the report

External listeners: 13; grades: 364 (the second presentation of the repeated clip is left out; the authors' grades are not used). Bootstrap: 10000 resamples of the listeners, seed 0, one generator for all the intervals. Systems: name of the report, label of `grades.csv` in brackets.

## Mean grade per system, all its pages pooled (Fig. 4a)

| System | Pages | Mean grade | 95 % interval |
|---|---|---|---|
| CUT (C): hard cut | 2 (4, 6) | 1.92 | 1.54 to 2.35 |
| INP (G): pretrained inpainting | 6 (1, 2, 3, 4, 5, 6) | 2.24 | 1.92 to 2.58 |
| XF (X): 8 s crossfade | 6 (1, 2, 3, 4, 5, 6) | 3.01 | 2.69 to 3.38 |
| PM (F2): pair model alone | 3 (1, 2, 3) | 3.28 | 2.85 to 3.72 |
| XF+ (Xplus): beat-aligned crossfade with band-wise fades | 4 (2, 4, 5, 6) | 3.42 | 3.15 to 3.67 |
| Ours (final): full system | 6 (1, 2, 3, 4, 5, 6) | 3.32 | 2.95 to 3.69 |
| earlier Ours (S_2_december): earlier 8,000-step version of ours, page 3 | 1 (3) | 3.85 | 3.31 to 4.31 |
| system S (Ours on page 1, earlier Ours on page 3) | 2 (1, 3) | 3.92 | 3.62 to 4.19 |

## Mean grade on each page (Table 3)

| Page | Pair | CUT (C) | INP (G) | XF (X) | PM (F2) | XF+ (Xplus) | Ours (final) | earlier Ours (S_2_december) |
|---|---|---|---|---|---|---|---|---|
| 1 | song05 → song08 | – | 2.4 | 2.2 | 2.7 | – | 4.0 | – |
| 2 | song03 → song02 | – | 2.8 | 3.6 | 3.4 | 3.5 | 3.2 | – |
| 3 | song18 → song22 | – | 2.1 | 3.3 | 3.8 | – | 3.2 | 3.8 |
| 4 | song10 → song27 | 2.1 | 2.2 | 2.8 | – | 3.4 | 3.4 | – |
| 5 | song17 → song19 | – | 2.1 | 2.6 | – | 3.5 | 2.7 | – |
| 6 | song20 → song11 | 1.8 | 1.9 | 3.5 | – | 3.4 | 3.5 | – |

## Paired differences per listener, on the pages where both systems appear (Fig. 4b)

| Difference | Pages | Mean per listener | 95 % interval | Listeners + / − / = | one-sided Wilcoxon p |
|---|---|---|---|---|---|
| Ours − INP | 1, 2, 3, 4, 5, 6 | +1.08 | +0.81 to +1.35 | 13 / 0 / 0 | 0.0001 |
| Ours − CUT | 4, 6 | +1.50 | +0.88 to +2.12 | 11 / 1 / 1 | 0.0010 |
| Ours − XF | 1, 2, 3, 4, 5, 6 | +0.31 | −0.10 to +0.77 | 7 / 4 / 2 | 0.1128 |
| Ours − XF+ | 2, 4, 5, 6 | −0.23 | −0.75 to +0.35 | 4 / 8 / 1 | 0.8193 |
| Ours − PM | 1, 2, 3 | +0.18 | −0.13 to +0.51 | 6 / 4 / 3 | 0.1406 |
| PM − INP | 1, 2, 3 | +0.85 | +0.51 to +1.21 | 11 / 0 / 2 | 0.0005 |
| XF − INP | 1, 2, 3, 4, 5, 6 | +0.77 | +0.37 to +1.14 | 10 / 3 / 0 | 0.0031 |
| XF+ − XF | 2, 4, 5, 6 | +0.27 | −0.15 to +0.62 | 8 / 2 / 3 | 0.0508 |

## Ours minus the 8 s crossfade, page by page (text; no figure)

| Difference | Pages | Mean per listener | 95 % interval | Listeners + / − / = | one-sided Wilcoxon p |
|---|---|---|---|---|---|
| Ours − XF, page 1 | 1 | +1.85 | +1.38 to +2.23 | 12 / 0 / 1 | 0.0002 |
| Ours − XF, page 2 | 2 | −0.38 | −1.15 to +0.54 | 3 / 7 / 3 | 0.7793 |
| Ours − XF, page 3 | 3 | −0.15 | −1.00 to +0.77 | 3 / 7 / 3 | 0.6924 |
| Ours − XF, page 4 | 4 | +0.54 | −0.15 to +1.31 | 6 / 3 / 4 | 0.1289 |
| Ours − XF, page 5 | 5 | +0.08 | −0.54 to +0.69 | 4 / 4 / 5 | 0.4414 |
| Ours − XF, page 6 | 6 | −0.08 | −0.92 to +0.77 | 3 / 5 / 5 | 0.5234 |

Mean grade without page 1 (one of the pairs we tuned on): Ours 3.18, XF 3.18.

## The four planned tests, with the Holm correction

| Test | Pages | Mean per listener | Listeners + / − / = | one-sided Wilcoxon p | Holm p |
|---|---|---|---|---|---|
| H1: Ours − XF | 1, 2, 3, 4, 5, 6 | +0.31 | 7 / 4 / 2 | 0.1128 | 0.3384 |
| H2: Ours − INP | 1, 2, 3, 4, 5, 6 | +1.08 | 13 / 0 / 0 | 0.0001 | 0.0005 |
| H3: PM − XF | 1, 2, 3 | +0.26 | 7 / 4 / 2 | 0.2041 | 0.3384 |
| H3: earlier Ours − XF | 3 | +0.54 | 7 / 4 / 2 | 0.1519 | 0.3384 |

## Pages without a pair model (4 to 6)

| Difference | Pages | Mean per listener | 95 % interval | Listeners + / − / = | one-sided Wilcoxon p |
|---|---|---|---|---|---|
| Ours − INP | 4, 5, 6 | +1.13 | +0.69 to +1.64 | 12 / 0 / 1 | 0.0002 |
| Ours − XF | 4, 5, 6 | +0.18 | −0.33 to +0.82 | 4 / 7 / 2 | 0.5884 |

## The three clips of ours made with an 8,000-step pair model, minus the crossfade of their page

Ours on pages 1 and 2, and the earlier 8,000-step version of ours on page 3. This reading was made after seeing the results.

| Difference | Pages | Mean per listener | 95 % interval | Listeners + / − / = | one-sided Wilcoxon p |
|---|---|---|---|---|---|
| 8,000-step clips − XF | 1, 2, 3 | +0.67 | +0.18 to +1.18 | 9 / 3 / 1 | 0.0212 |

## Top grades (5) and low grades (1 or 2) per system (unplanned count)

| System | Grades | Top grades | Share | Listeners who gave one | Pages with one | Low grades | Share |
|---|---|---|---|---|---|---|---|
| CUT (C) | 26 | 1 | 0.04 | 1 | 1 | 22 | 0.85 |
| INP (G) | 78 | 2 | 0.03 | 2 | 2 | 48 | 0.62 |
| XF (X) | 78 | 9 | 0.12 | 4 | 5 | 28 | 0.36 |
| PM (F2) | 39 | 6 | 0.15 | 5 | 3 | 10 | 0.26 |
| XF+ (Xplus) | 52 | 4 | 0.08 | 3 | 3 | 6 | 0.12 |
| Ours (final) | 78 | 15 | 0.19 | 7 | 6 | 21 | 0.27 |
| earlier Ours (S_2_december) | 13 | 3 | 0.23 | 3 | 1 | 2 | 0.15 |

## Favourite clips (Fig. 5a; unplanned count)

For each listener and each page, the clip or clips with the listener's highest grade of the page share one point (ties shared). A system is counted on its own pages: its share is its points divided by the number of listener-pages where it is present. All the clips of a page compete, the earlier version of ours included.

| System | Points | Listener-pages | Share | Share on the pages with XF+ (2, 4, 5, 6) |
|---|---|---|---|---|
| Ours (final) | 28.12 | 78 | 0.36 | 0.30 |
| XF+ (Xplus) | 18.03 | 52 | 0.35 | 0.35 |
| PM (F2) | 8.45 | 39 | 0.22 | 0.21 |
| XF (X) | 14.78 | 78 | 0.19 | 0.22 |
| CUT (C) | 2.00 | 26 | 0.08 | 0.08 |
| INP (G) | 2.45 | 78 | 0.03 | 0.05 |
| earlier Ours (S_2_december) | 4.17 | 13 | 0.32 | – |

## "I heard a defect or a cut" box

| System | Ticked | Grades | Share |
|---|---|---|---|
| CUT (C) | 5 | 26 | 0.19 |
| INP (G) | 12 | 78 | 0.15 |
| XF (X) | 1 | 78 | 0.01 |
| PM (F2) | 4 | 39 | 0.10 |
| XF+ (Xplus) | 2 | 52 | 0.04 |
| Ours (final) | 5 | 78 | 0.06 |
| earlier Ours (S_2_december) | 0 | 13 | 0.00 |

## The listeners

Music practice (asked once): 8 amateur, 5 none.
Listening on (asked on each page; 78 answers): 54 headphones, 24 speakers. Every listener gave the same answer on all pages: 9 listeners headphones, 4 listeners speakers.
Knew the songs (asked on each page; 78 answers): 38 both, 28 one, 12 none.

## Listeners against FAD, per system (Fig. 5b)

The FAD ratio is the MERT FAD of the system's renders to real passages of the same songs, divided by the FAD of real music to itself (column `fad_mert_ratio` of `results/13_metrics/zone_situate.csv`). It is computed on all renders of a system, not only on the graded clips. Ours is system S on page 1, F1 on pages 2 and 3 and F6 on pages 4 to 6: the FAD table has one row for each, and Fig. 5b plots their mean (last row).

| System (listening study) | System (FAD table) | Listeners' mean grade | FAD ratio | Songs |
|---|---|---|---|---|
| INP (G) | G | 2.24 | 1.69 | 19 |
| PM (F2) | P | 3.28 | 1.83 | 8 |
| Ours (final) | S | 3.32 | 2.29 | 4 |
| Ours (final) | F1 | 3.32 | 2.38 | 9 |
| Ours (final) | F6 | 3.32 | 2.44 | 16 |
| Ours (final), as plotted: mean of its rows | S, F1, F6 | 3.32 | 2.37 | – |
