# Pilot blind test: results

n = 12 clips, 2 listeners (the two authors), 3 pairs.

## Per system (mean of the 3 pairs)

| System | Listener 1 | Listener 2 | Mean |
|---|---|---|---|
| X, crossfade | 1.00 | 2.67 | 1.83 |
| G, pretrained model alone | 2.33 | 1.33 | 1.83 |
| P, pair model alone | 3.00 | 3.33 | 3.17 |
| S, full system | 3.67 | 4.00 | 3.83 |

## Song 05 → Song 08

| System | Listener 1 | Listener 2 | Mean |
|---|---|---|---|
| X | 1.00 | 4.00 | 2.50 |
| G | 1.00 | 1.00 | 1.00 |
| P | 2.00 | 3.00 | 2.50 |
| S | 4.00 | 4.00 | 4.00 |

## Song 03 → Song 02

| System | Listener 1 | Listener 2 | Mean |
|---|---|---|---|
| X | 1.00 | 3.00 | 2.00 |
| G | 2.00 | 1.00 | 1.50 |
| P | 5.00 | 4.00 | 4.50 |
| S | 4.00 | 3.00 | 3.50 |

## Song 17 → Song 20

| System | Listener 1 | Listener 2 | Mean |
|---|---|---|---|
| X | 1.00 | 1.00 | 1.00 |
| G | 4.00 | 2.00 | 3.00 |
| P | 2.00 | 3.00 | 2.50 |
| S | 3.00 | 5.00 | 4.00 |

## Agreement between listeners

- Spearman on the 12 clips: 0.41 (12 clips rated by both).
- Repeat Song 05 → Song 08 (system P): gap listener 1 = 0.00, listener 2 = 0.00.
- Repeat Song 03 → Song 02 (system G): gap listener 1 = 0.00, listener 2 = 0.00.
- Repeat Song 17 → Song 20 (system P): gap listener 1 = 1.00, listener 2 = 0.00.
- Mean gap over the 3 repeats (2 listeners): 0.17.

## The judge and the change of timbre on the 12 clips

Mean over the 3 pairs. Judge: higher = junction judged better. Timbre: higher = larger change inside the zone.

| System | J entry | J arrival | J inside, min | Timbre max |
|---|---|---|---|---|
| X, crossfade | 33.87 | 37.31 | 31.54 | 0.18 |
| G, pretrained model alone | 33.11 | 37.60 | 27.64 | 0.16 |
| P, pair model alone | 34.20 | 29.78 | 27.14 | 0.30 |
| S, full system | 37.76 | 38.02 | 29.30 | 0.21 |

Order of the systems by each measure (best first):
- J_entree: S > P > X > G
- J_arrivee: S > G > X > P
- J_dedans_min: X > S > G > P
- timbre_max: G > X > S > P
- listeners: S > P > X > G
