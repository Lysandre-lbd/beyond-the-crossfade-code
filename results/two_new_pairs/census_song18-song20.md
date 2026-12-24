# Census: the chain with nobody in the loop

On this pair, the full system gives, with no intervention, at least one render that passes its checks on **1**; the pretrained model alone on **0**; the pair model alone on **1** (when the pair has one).
Passing the checks is not sounding good: nobody listened to these renders.

Each cell: renders passing / renders (duplicates at 0.94, renders with an invented voice, best Audiobox PQ on the zone).

| n | Pair | Category | Pair model | Full system | Pair model alone | Pretrained alone |
|---|---|---|---|---|---|---|
| 1 | Song 18 → Song 20 | own songs | yes | 5/6 (2 duplicates, voice 0, best PQ 8.38) | 2/6 (0 duplicates, voice 0, best PQ 8.38) | 0/6 (0 duplicates, voice 6, best PQ 7.82) |
