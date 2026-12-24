# Census: the chain with nobody in the loop

On 12 pairs, the full system gives, with no intervention, at least one render that passes its checks on **7**; the pretrained model alone on **2**; the pair model alone on **3** of the 4 pairs that have one.
Passing the checks is not sounding good: nobody listened to these renders.

Each cell: renders passing / renders (duplicates at 0.94, renders with an invented voice, best Audiobox PQ on the zone).

| n | Pair | Category | Pair model | Full system | Pair model alone | Pretrained alone |
|---|---|---|---|---|---|---|
| 1 | Song 18 → Song 22 | ready (strict) | yes | 5/6 (1 duplicates, voice 0, best PQ 8.28) | 1/6 (1 duplicates, voice 0, best PQ 8.42) | 0/6 (0 duplicates, voice 6, best PQ 8.28) |
| 2 | Song 24 → Song 27 | ready (broad) | yes | 0/6 (0 duplicates, voice 0, best PQ 8.00) | 1/6 (0 duplicates, voice 0, best PQ 8.37) | 2/6 (0 duplicates, voice 4, best PQ 8.02) |
| 3 | Song 20 → Song 17 | ready (strict) | no | 5/6 (0 duplicates, voice 1, best PQ 8.11) | — | 1/6 (0 duplicates, voice 4, best PQ 8.17) |
| 4 | Song 17 → Song 28 | ready (broad) | no | 6/6 (0 duplicates, voice 0, best PQ 7.84) | — | 0/6 (0 duplicates, voice 6, best PQ 8.34) |
| 5 | Song 28 → Song 20 | ready (broad) | no | 1/6 (0 duplicates, voice 0, best PQ 7.93) | — | 0/6 (0 duplicates, voice 6, best PQ 7.93) |
| 6 | Song 10 → Song 24 | ready (broad) | no | 0/6 (0 duplicates, voice 0, best PQ 8.09) | — | 0/6 (0 duplicates, voice 1, best PQ 8.23) |
| 7 | Song 25 → Song 29 | ready (broad) | no | 0/6 (1 duplicates, voice 1, best PQ 8.04) | — | 0/6 (0 duplicates, voice 6, best PQ 8.13) |
| 8 | Song 16 → Song 04 | ready (broad) | no | 0/6 (3 duplicates, voice 0, best PQ 8.25) | — | 0/6 (0 duplicates, voice 6, best PQ 8.08) |
| 9 | Song 03 → Song 02 | hard | yes | 3/6 (4 duplicates, voice 0, best PQ 8.09) | 0/6 (0 duplicates, voice 0, best PQ 8.21) | 0/6 (0 duplicates, voice 5, best PQ 8.04) |
| 10 | Song 05 → Song 08 | hard | yes | 6/6 (5 duplicates, voice 0, best PQ 7.55) | 2/6 (0 duplicates, voice 0, best PQ 7.78) | 0/6 (0 duplicates, voice 6, best PQ 7.78) |
| 11 | Song 08 → Song 14 | hard | no | 0/6 (0 duplicates, voice 2, best PQ 8.21) | — | 0/6 (0 duplicates, voice 6, best PQ 8.06) |
| 12 | Song 10 → Song 18 | hard | no | 6/6 (0 duplicates, voice 0, best PQ 8.08) | — | 0/6 (0 duplicates, voice 3, best PQ 8.27) |
