# 07_blind_test: the judge on our interludes

The second half of RQ1 (report section 4.2). The precedence judge (`01_judge`) is slid along the interludes we generated and graded ourselves during development: J(t) is its score for "the 8 s after t follow the 8 s before t". Three questions, with definitions written before the first number:

1. **Where does an interlude break?** While listening, we pressed a key where something sounded wrong (the *marks*). Is J lower at a mark than elsewhere in the same render (AUC)?
2. **Which interlude is better?** For two renders graded in the same sitting (a *listening page*), does the judge prefer the one the grader preferred?
3. **Does the judge prefer a plain crossfade** of the same two songs, with the same exit, arrival and zone length?

Two hand-made measures are computed at the same instants for comparison: the change of timbre and the level jump.

| File | What it does |
|---|---|
| `judge_windows.py` | encodes every 8 s window of a render once, then scores any junction from the cached codes |
| `sound_curves.py` | the two hand-made measures |
| `crossfade_reference.py` | finds where each graded render leaves A and enters B, and builds the plain crossfade |
| `judge_vs_ears.py` | the judge against the marks, the preferences and the crossfade |

The pilot blind test is in `extras/07_pilot_blind_test`, and the listening study is `14_listening_study`.

## How to run

The folder cannot be rerun from what is shipped: it needs our graded renders (audio) and two inventories of them, which are not shipped. With these, the songs prepared by `00_data` and the judge's weights (`01_judge`), three stages in this order: (1) encode the renders, (2) `crossfade_reference.py`, (3) `judge_vs_ears.py`.

```bash
python 07_blind_test/crossfade_reference.py --inventory rated_renders.json --songs work/songs --out alignment.json --encode \
       --weights <judge checkpoint> --codes work/judge_codes
python 07_blind_test/judge_vs_ears.py --inventory rated_pages.json --alignment alignment.json --codes work/judge_codes \
       --curves work/sound_curves --weights <judge checkpoint> --out results/07_blind_test/judge_vs_ears.json
```

- The two inventories point to audio. `rated_renders.json` is a list of renders with `md5`, `audio`, `debut_zone_s`, `fin_zone_s` (zone start and end in the file, s) and `paire` (`[A, B]`). `rated_pages.json` groups the same renders by listening page, with grades, marks and preferences; its fields are in the docstring of `judge_vs_ears.py` (French names, as our pages exported them).
- Stage 1 has no command line: `crossfade_reference.py --encode` writes the judge's codes of the crossfades only; those of the renders come from `WindowEncoder(weights, codes_dir).render(audio, md5, extra=[zone start, zone start − 8, zone end, zone end − 8])` in `judge_windows.py`, called once per render; a render without codes is counted as not measured.
- Encoding runs on the CPU (Demucs, then MERT-v1-95M): 40 to 50 s for a 55 s render.

## What we found

245 graded renders; every number is read from `results/07_blind_test/judge_vs_ears.json`, the output of our run.

| Question | Result |
|---|---|
| Where it breaks: AUC on 546 marks over 188 renders | judge **0.83** [0.79; 0.86]; change of timbre 0.72; level jump 0.65; position alone 0.75 |
| Which is better: agreement with the grader on 239 pairs of renders | weakest junction in the zone **48 %** [37 %; 58 %]; the eight measures range from 42 % to 59 % |
| Against the crossfade | on **73 %** of renders (171 of 234) the crossfade's weakest junction scores at least as high as ours |

- The judge locates breaks, better than the hand-made measures and for every type of mark (0.80 to 0.86).
- It cannot rank interludes: against the grader's preferences it is at chance (Spearman with the grade −0.04).
- It measures what is plausible, not what is good. So selection went to gates and duplicate checks (`11_selection`), and a measure that ranks interludes became the question of `13_metrics`.

## Reading `judge_vs_ears.json`

`summary` holds the numbers of the table above. `full` keeps the French names of our listening pages:

- Measures of a render. `J_entree`, `J_arrivee`: the judge at the entry of the zone and at the arrival in B. `J_dedans_min`, `J_dedans_moy`: minimum and mean of J at the junctions whose two windows lie inside the zone (the "weakest junction" is `J_dedans_min`). `J_large_min`, `J_large_moy`: the same over the whole zone. `timbre_max`: largest change of timbre. `saut_max_db`: largest level jump.
- Blocks. `marques`: question 1 (`J`, `timbre`, `saut` = judge, change of timbre, level jump). `marques_controles`: the same on subsets: `tous` all marks, with position alone (`proche_fin_de_zone`, `proche_debut_de_zone`: closeness to the end, to the start of the zone); `interieur` marks more than 2 s from both ends; `type_N` by type of mark (0 none given, 2 fade, 3 abrupt change of style, 4 arrival in B); `evenements_du_squelette` the skeleton's own events (`gestes`) and how many were marked (`gestes_marques`). `accord_dans_la_page`: question 2. `meilleur_de_page`: does the best-graded render of a page have the best score (`hasard` = chance). `spearman_note_centree`: rank correlation with the grade centred per listening. `fondu`: question 3, the crossfade, at `entree`, `arrivee`, `dedans_moy`, `dedans_min`; `rendu_mediane`, `fondu_mediane` are the medians of J for our renders and the crossfades, `part_rendu_au_dessus` the share of renders that score above their crossfade.
- Fields. `accord`: agreement. `n_paires`: pairs of renders (in `marques`, `paires` counts pairs of a marked and an unmarked instant). `n_ecoutes`: listenings (one sitting on one page). `n_rendus`, `rendus`: renders. `n_marques`: marks; `n_marques_hors_zone_ou_sans_jonction`: marks outside the zone or with no junction nearby. `n_preferences`: pairs that come from an explicit "which do you prefer?" answer, the others from the grades. `ic95`: 95 % interval; `ic95_grappes`: bootstrap over listenings (clusters); `ic95_wilson`: Wilson interval.
- End of the file. `rendus_mesures`, `rendus_sans_audio`, `rendus_sans_cache`: renders measured, without audio, without judge codes. `longueur_zone_s`: shortest, median and longest zone (s). `J_dedans_non_defini_zone_courte`: renders whose zone is too short for `J_dedans`.

## Limits

- The marks and the grades are the authors' own, on renders made during development. The judge is compared with external listeners in `14_listening_study`.
