# NOTICE

© 2026 Lysandre Laborde and Kaan Özen. Course project, Machine Learning and Signal Processing, Université Laval. The precedence judge (`01_judge`, and its use in `07_blind_test` and `13_metrics`) is Kaan Özen's work; everything else is Lysandre Laborde's.

This folder is handed in for the evaluation of the course project. It has no LICENSE file: all rights reserved. The code may be read and run for that evaluation. The four files listed under "Code adapted from third parties" keep the licence of the code they follow.

## Third-party tools

| Tool | Used in | Source | Licence |
|---|---|---|---|
| Stable Audio 3 (medium) and its MLX port, code | `03_pretrained`, `05_pair_model`, `06_full_system`, `appendix_B/12_arrival_in_b` | github.com/Stability-AI/stable-audio-3, commit 790793b, folder `optimized/mlx` | MIT, © 2026 Stability AI |
| Stable Audio 3, model weights | same | downloaded by the port's installer | Stability AI Community License (stability.ai/license), to be accepted by whoever installs them |
| T5Gemma text encoder (loaded by the port) | same | Google | Google's Gemma terms |
| underfit, LoRA trainer whose conventions the port's trainer follows | `05_pair_model` (not installed: our "overfit on a few files" training comes from it) | github.com/dada-bots/underfit | MIT, © 2026 Dadabots |
| MLX | the same four folders | github.com/ml-explore/mlx | MIT, Apple |
| Demucs 4.1.0, model `htdemucs` | `00_data`, `01_judge`, `07_blind_test`, `06_full_system`, `11_selection`, `13_metrics` | github.com/facebookresearch/demucs (4.1.0 installed from github.com/adefossez/demucs) | code: MIT, Meta. Weights: "not clear" according to the author's README (trained on MusDB, partly research-only, and on Meta's own songs) |
| Beat This! 1.1.0 | `00_data`, `appendix_B/09_medley_analysis` | github.com/CPJKU/beat_this | MIT, code and weights (its README warns that some training files are copyrighted or under limited Creative Commons licences) |
| All-In-One, MLX port 1.0.14 | `00_data` (sections) | github.com/ssmall256/all-in-one-mlx, port of github.com/mir-aidj/all-in-one | MIT, code and weights (model card huggingface.co/taejunkim/allinone) |
| MERT-v1-95M, MERT-v1-330M | `01_judge`, `07_blind_test`, `13_metrics` | huggingface.co/m-a-p | CC BY-NC 4.0: non-commercial |
| Audiobox Aesthetics | `13_metrics/audiobox_measure.py`, called by `11_selection`, `14_listening_study`, `15_census` | github.com/facebookresearch/audiobox-aesthetics | CC BY 4.0 (code and weights) |
| LAION-CLAP (with the `roberta-base` text encoder, MIT) | `13_metrics` | github.com/LAION-AI/CLAP | CC0-1.0 |
| Whisper large-v3-turbo through mlx-whisper | `appendix_B/09_medley_analysis` | github.com/ml-explore/mlx-examples (whisper), weights `mlx-community/whisper-large-v3-turbo` | MIT |
| Acoustic Kit Two Handed, drum samples by crash_noise_division | `appendix_B/08_concert_drummer` (not provided: its README gives the address and the checksum) | files.renoise.com/forum/downloads/Instruments/Crash_noise_division-Acoustic_Kit_Two_Handed/ | CC0 |
| SongEval | `13_metrics` | github.com/ASLP-lab/SongEval | unclear (LICENSE: Apache-2.0; README: CC BY-NC-SA 4.0): we follow the stricter one |
| MuQ, MuQ-Eval | `13_metrics` | github.com/tencent-ailab/MuQ, github.com/dgtql/MuQ-Eval | weights CC BY-NC 4.0; MuQ-Eval MIT |
| TuneJury | `13_metrics` | github.com/yonghyunk1m/TuneJury | CC BY-NC 4.0 |
| COCOLA | `13_metrics` | github.com/gladia-research-group/cocola | MIT |
| essentia | `appendix_B/09_medley_analysis`, `13_metrics` | github.com/MTG/essentia | AGPL-3.0 |
| Rubber Band 4.0.0, command-line tool | `10_choosing/audio.py` (used by `02_baselines`, `06_full_system`), `04_stems_only`, `14_listening_study` | breakfastquay.com/rubberband | GPL-2.0-or-later (or commercial); run as a separate program |
| FFmpeg | `00_data`, `07_blind_test`, `13_metrics`, `14_listening_study`, `appendix_B/08_concert_drummer` | ffmpeg.org | LGPL-2.1+ / GPL depending on the build; run as a separate program |
| PyTorch, torchaudio | several | pytorch.org | BSD-3-Clause, BSD-2-Clause |
| Hugging Face transformers | `01_judge`, `13_metrics` | github.com/huggingface/transformers | Apache-2.0 |
| huggingface_hub, safetensors, OmegaConf, Hydra | `13_metrics` (to download and load the measure models) | github.com/huggingface/huggingface_hub, github.com/huggingface/safetensors, github.com/omry/omegaconf, github.com/facebookresearch/hydra | Apache-2.0, Apache-2.0, BSD-3-Clause, MIT |
| librosa | several | librosa.org | ISC |
| pyloudnorm | `07_blind_test`, `13_metrics`, `14_listening_study`, `appendix_B/08_concert_drummer` | github.com/csteinmetz1/pyloudnorm | MIT |
| NumPy, SciPy, pandas, soundfile | almost everywhere | numpy.org, scipy.org, pandas.pydata.org, github.com/bastibe/python-soundfile | BSD-3-Clause (libsndfile: LGPL-2.1) |

The non-commercial licences (MERT, MuQ, TuneJury, possibly SongEval), the Stability AI Community License and the unclear licence of the Demucs weights suit a course project; they would have to be read again before any other use.

## Code adapted from third parties

No other file contains third-party code.

| File | What follows third-party code | From, licence |
|---|---|---|
| `06_full_system/generate.py` | the denoising step and the schedule calls of the sampling loop follow the port's inpainting sampler (the model, the encoders and the adapter are the port's modules, imported) | Stable Audio 3, `optimized/mlx`: MIT, © 2026 Stability AI |
| `appendix_B/12_arrival_in_b/regenerate_end.py` | the same sampling loop, with the change this variant tests | same |
| `05_pair_model/make_masked_trainer.py` | holds, as text to match, the few lines of the port's trainer `scripts/lora_train_mlx.py` that it replaces at run time (six edits, 18 changed lines); the trainer itself is not copied | same |
| `01_judge/remove_vocals.py` | the normalisation before separation follows a few lines of `demucs/separate.py` | Demucs: MIT, © Meta Platforms, Inc. and affiliates |

### MIT License (Stable Audio 3, © 2026 Stability AI; Demucs, © Meta Platforms, Inc. and affiliates)

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

## Data

No audio, no trained model and no listener name is provided (see `README.md`). The listeners' grades are anonymised (L01, L02, …) in `results/14_listening_study/`.
