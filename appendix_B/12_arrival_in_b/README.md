# 12_arrival_in_b: three variants of the arrival in B

Backs Appendix B of the report: "The arrival in B was the defect one author marked most in development; three variants (instruments that retreat before B, a zone extended into B, a regenerated ending) brought no gain." Each variant changes **one thing** in the full system (`06_full_system`) and is compared with a *control*: a render of the unchanged full system that we had already graded, on the same pair, at the same cut points and with the same seed.

| Variant | File | What changes |
|---|---|---|
| A. The band retreats before B (arm T1) | `band_retreats.py` | **the skeleton**: over the last 2 beats before B's first beat, A's drums stop and the loop of B's first bar loses its bass, as the band does in the medley of `appendix_B/09_medley_analysis` |
| B. The zone extended into B (arms B1, B2) | `zone_into_b.py` | **the tasks**: the repainted zone goes on for 2 bars of B and the noise map goes down to 0 in a straight line (B1); B2 also plays B's own instrumental in the guide during the second half of the zone |
| C. The end regenerated | `regenerate_end.py` | **the sampler**: after the 8 denoising steps, the last 2 seconds of the zone are noised again to 0.5 and denoised again, 3 times |
| | `arrival_measures.py` | level jump at B's first beat, timbre slope, resemblance to the control, level profile |
| | `pair_folder.py` | copies the pair folder of a control and keeps the tasks of the chosen seeds |

## How to run

From the repository root. You first need a control: a pair folder of the full system, generated and assembled (see `06_full_system`). Below, `$P` is `work/pairs/song18-song22`, the control is `$P/06_full_system` with arm `pre` (no pair model), and `<sa3>` is the folder `optimized/mlx` of the Stable Audio 3 repository. Copy the exit and the arrival in full from the control's `skeletons.json` (`tA`, `arrival_s`; rounded below) and its seeds from `results_pre.json`.

```bash
# The arm below is `pre` (pretrained model); write `lora` instead when the control was made with a pair model, as ours was.
# Variant A, at the control's seed (1038501 = seed0 + 1)
python appendix_B/12_arrival_in_b/band_retreats.py prepare work/songs song18 song22 $P/12_band_retreats --exit 97.35 --arrival 2.94 --seed0 1038500 --seeds 1
python 06_full_system/run_pair.py generate $P/12_band_retreats --sa3 <sa3>
python 06_full_system/run_pair.py assemble work/songs $P/12_band_retreats --arm pre --A song18 --B song22
python appendix_B/12_arrival_in_b/arrival_measures.py compare $P/12_band_retreats pre $P/06_full_system pre 1038501 --after 2   # → arrival_pre.json
python appendix_B/12_arrival_in_b/arrival_measures.py profile $P/12_band_retreats pre                                            # → arrival_profile_pre.json
# Variant B (arm B1 or B2), on three seeds of the control; then `arrival_measures.py compare` as above
python appendix_B/12_arrival_in_b/zone_into_b.py prepare work/songs $P/06_full_system $P/12_zone_into_b_B1 --arm B1 --seeds 1038501,1038502,1038503
python 06_full_system/run_pair.py generate $P/12_zone_into_b_B1 --sa3 <sa3>
python appendix_B/12_arrival_in_b/zone_into_b.py assemble work/songs $P/12_zone_into_b_B1 --arm pre --A song18 --B song22
# Variant C; its generator runs with the Python of the Stable Audio 3 port; then `run_pair.py assemble` and `compare` as above
python appendix_B/12_arrival_in_b/regenerate_end.py prepare $P/06_full_system $P/12_regenerate_end --seeds 1038501,1038502,1038503
<sa3>/.venv/bin/python appendix_B/12_arrival_in_b/regenerate_end.py generate $P/12_regenerate_end/tasks.json $P/12_regenerate_end/raw_pre --sa3 <sa3> --main-python "$(which python)"
```

- Variant B: applied as they are, the gates of `11_selection` would count B's real voice, laid back over the extension, as a generated voice, and measure the exit jump at the wrong instant. `zone_into_b.py assemble` measures them without that voice, with the hand-over at the end of the extension; `results_<arm>.json` holds this verdict (`gates`) and the unadapted one (`raw_gates`).
- Variant C: `regenerate_end.py fidelity` checks that with `--passes 0` the sampler gives back the control's render (usage in the docstring).

## What we found

Every render is in [`results/appendix_B/12_arrival_in_b/renders.csv`](../../results/appendix_B/12_arrival_in_b/renders.csv). In that table the column `attempt` names the script of the variant, the rows "witness of …" are the controls, and `recipe` means the unchanged full system. The table is shipped as it is: no script of the repository writes it.

- **A: the gates pass, the grades do not move.** One render on each of two pairs, our grades from 1 to 5, two listenings: 3.0 against 3.5 for the control (Song 18 → Song 22) and 3.5 against 4.0 (Song 24 → Song 27). Our rule, written before listening, kept the variant only if its grade was at least the control's. The retreat is in the render (the low band of the last second follows the guide within 0.7 dB), but the overall level moves by −0.6 and +0.2 dB only (−9 dB in the medley), because the keyboards of B's loop go on. On a third pair the retreat left a drop-out of 1.52 s in the skeleton: refused before any generation.
- **B and C: renders passing the gates**, of 9 (three seeds on Song 18 → Song 22, Song 24 → Song 27, Song 20 → Song 28): the controls 6 (3, 1, 2), B1 6 (3, 2, 1), B2 4 (3, 0, 1; the last one depends on the random draw of the generated-voice gate), C 3 (0, 1, 2).
- **B1 changes nothing that can be heard**: its 6 passing renders resemble the control at 0.954 to 0.999 on the arrival window, above the 0.94 rule of `11_selection`.
- **B2 adds a defect**: on two pairs B's first beat comes with a level jump of +5.4 to +6.1 dB (controls: −1.6 and −2.8 dB), and 5 renders are refused (3 for a drop-out, 2 for a generated voice). Nobody listened to the renders of variant B: it has no grade.
- **C is worse.** The fidelity check passed (0.999). On Song 18 → Song 22 every render is lost: a drop-out of 0.37 to 0.50 s opens just before B, and B's first beat then jumps by +9.5 to +12.3 dB (control: +0.9 dB). No listening page was made.

Limits: the evidence is thin (2 graded renders for A, 9 ungraded renders per arm for B and C, one listener), and no measure of `arrival_measures.py` ranks the grades, so every variant still needs a listening. Not built: B's real voice starting over A before the instruments change, as in the medley; it breaks the rule that no voice goes into the repainted zone.

Third-party tools and licences: see `NOTICE.md`. `regenerate_end.py` repeats the sampling loop of `06_full_system/generate.py`, which is adapted from the Stable Audio 3 MLX port (MIT); `NOTICE.md` lists both files.
