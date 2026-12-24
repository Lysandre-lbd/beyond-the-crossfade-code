# 01_judge: the precedence judge

A small model that answers one question: **do these 8 s of music, Y, musically follow these 8 s, X?** (report, Sections 3.1 and 4.2, Table 2). Each window is read through a frozen music model (MERT-v1-95M); "before" and "after" go through two different trained encoders, and the score is `scale · (a · W · b)`. It is trained only on real songs: the 8 s before a cut lead to the 8 s after it, so the labels are free. Why two encoders: the usual measures (cosine of embeddings, timbre distance) measure resemblance, and a resemblance score is symmetric: swap X and Y and it does not change, so it cannot tell which comes first. The reversed-order test is therefore the central test.

| Step | File | What it does |
|---|---|---|
| 1 | `remove_vocals.py` | Demucs `htdemucs` removes the vocals of every 30 s preview (our interludes have none); flags the previews more than 20 dB under the median, for a person to listen to. |
| 2 | `split_by_artist.py` | 80 / 10 / 10 % split **by artist**, so the judge cannot succeed by recognising an artist; the 33 artists with more than 42 songs go to training. |
| 3 | `extract_mert.py` | Each 8 s window (starts 1, 3, …, 19 s, and 21 s for previews of 30 s or more) is encoded **alone** by frozen MERT: mean of the 12 layers, 16 vectors of 768. Encoded with the whole clip, the vectors of X would already contain Y (the leak control). Also the windows that start 0.5 s and 1 s after each cut (the splice control). |
| 4 | `build_examples.py` | Cuts at 9, 11, …, 19 s; the true pair and three kinds of decoys (another song, the reversed order, a later passage of the same song); evaluation pairs fixed once with a seed. |
| 5 | `train_judge.py` | Contrastive training (InfoNCE): the true Y must win against the other songs' Y in the batch of 128, the reversed pair, and a later passage of the same song. AdamW 3·10⁻⁴, weight decay 0.01, stop after 6 epochs without progress on validation. |
| 6 | `evaluate_judge.py`, `mfcc_baseline.py` | Tests 1–3 and the splice control, for the judge and three baselines, with 95 % intervals by resampling whole songs. |
| — | `judge_model.py` | Two `WindowEncoder`s (projection 768 → 256, learned positions, 2-layer transformer with 4 heads, attention pooling) and the bilinear score. 2.58 M trained parameters (1.26 M for the symmetric control). |
| — | `score_audio.py` | `AudioJudge(checkpoint).score(x_audio, y_audio)` on any two sounds: Demucs, last 8 s of X, first 8 s of Y, MERT, judge. |

## The notebooks it was trained with (`colab/`)

The judge was built and trained on Google Colab by Kaan Özen. `colab/` holds that code as it ran, in French: outputs are cleared, the identifiers of the excerpts are masked and the comments and messages tidied; nothing it computes is changed.

| File | What it does |
|---|---|
| `notebooks/01_retirer_voix.ipynb`, `03_controle_ecoute.ipynb` | remove the vocals of every excerpt (Demucs); gather the excerpts to check by ear |
| `notebooks/02_representations_mert.ipynb` | encodes each 8 s window alone with MERT |
| `notebooks/04_preparer_exemples.ipynb` | builds the training, validation and test pairs |
| `notebooks/05_juge.ipynb` | trains the judge and its two controls, then runs the tests of Table 2 |
| `notebooks/06_mfcc_et_blancs.ipynb` | timbre baseline, and the test with a skipped second |
| `notebooks/07_score.ipynb` | checks `src/score.py` against the trained judge |
| `src/`: `instrumentaux.py`, `repartition.py`, `juge_modele.py`, `score.py`, `figures.py` | list of the excerpts kept; split by artist; the model; the scoring function; the figures |

The scripts at the root of this folder are the same steps as command-line programs, so that the other steps can call the judge on one machine; `score_audio.py` gives the scores of notebook 07 again (correlation 0.9991 on 30 cuts).

## How to run

`my_songs.csv` is your own list of previews, with the columns `id`, `artist` and `kept` (yes/no); the previews are `<id>.mp3` files in one folder.

```bash
cd 01_judge
pip install -r requirements.txt
export HF_HUB_OFFLINE=0                       # first run only: downloads MERT-v1-95M and htdemucs
python remove_vocals.py  --previews <previews folder> --out ../work/judge/vocal_free          # ~17 s per preview on CPU
python split_by_artist.py --songs my_songs.csv --out ../work/judge/split.csv
python extract_mert.py   --vocal-free ../work/judge/vocal_free --out ../work/judge/mert       # ~5 s per preview on CPU
python mfcc_baseline.py  --vocal-free ../work/judge/vocal_free --windows ../work/judge/mert/windows --out ../work/judge/mfcc
python build_examples.py --windows ../work/judge/mert/windows --shifted ../work/judge/mert/shifted --split ../work/judge/split.csv --out ../work/judge/pairs
python train_judge.py    --windows ../work/judge/mert/windows --split ../work/judge/split.csv --validation-pairs ../work/judge/pairs/pairs_validation.csv --out ../work/judge/judge.pt
python evaluate_judge.py --pairs ../work/judge/pairs/pairs_test.csv --windows ../work/judge/mert/windows --shifted ../work/judge/mert/shifted --whole ../work/judge/mert/whole --mfcc ../work/judge/mfcc --judge ../work/judge/judge.pt --out ../work/judge/judge_tests.csv
python score_audio.py ../work/judge/judge.pt end_of_A.wav start_of_B.wav
```

`train_judge.py --symmetric` trains the one-encoder control, and `--whole ../work/judge/mert/whole` the leak control; `evaluate_judge.py` accepts several checkpoints after `--judge`. We trained on Colab (one Tesla T4): Demucs 6.2 h, MERT 4.2 h, training 8 min per judge.

Data: thirty-second excerpts of pop songs, split by artist into 6,710 / 862 / 841 songs. The previews, the song list, the evaluation pairs and the checkpoints are not provided, so these commands give a new judge on your own previews, not our exact numbers.

## What we found

Table 2 of the report: the output of `evaluate_judge.py` for our run, on the 841 test songs. The same rates, with the number of pairs and their 95 % intervals, are in `results/01_judge/judge_tests.csv`.

| Model | Test 1: another song | Test 2: reversed order | Test 3: later in the same song | Test 2, 0.5 s skipped | Test 2, 1 s skipped |
|---|---|---|---|---|---|
| Cosine of mean MERT vectors | 97.5 % | 50 % | 68.0 % | 50 % | 50 % |
| Timbre distance (MFCC) | 93.7 % | 50 % | 70.2 % | 50 % | 50 % |
| Symmetric judge (one encoder) | 99.8 % | 50 % | 77.6 % | 50 % | 50 % |
| **Our judge (two encoders)** | **100.0 %** | **93.2 %** [92.4; 94.0] | **91.3 %** [90.1; 92.5] | **75.7 %** | **71.8 %** |
| Our judge, whole clip encoded at once (leak) | 100 % | 98.6 % | 98.5 % | — | — |

- "Leads to" can be learned from real music, and it is not resemblance: every symmetric measure is at 50 % on the reversed order, the judge at 93.2 %.
- About 20 points of the 93.2 % come from the continuity at the splice: with 1 s of the song skipped between X and Y, the judge still finds the order 71.8 % of the time.
- Encoding the whole clip at once would have inflated the result by 5 to 7 points (98.6 %).
- On validation, test 2 stays between 91.6 and 94.0 % for cuts from 9 to 19 s: the judge does not rely on the start of the preview.
- `score(x_audio, y_audio)` agrees with the scores of the training chain (correlation 0.9991, same decision on 30 of 30 cuts).

## Limits

- The judge has heard only real songs. On our interludes it locates the instants where one of us hears a defect (AUC 0.83 on 546 marks), but it does **not** sort our renders as that listener does (48 % agreement within a page), and it prefers a plain crossfade to 73 % of our renders (`07_blind_test`). So it does not select interludes: gates and a quality predictor do (`11_selection`).
- It sees only 8 s on each side of a junction: no long structure, never a 30 s interlude as a whole.
- One configuration only, chosen in advance, not tuned. Not tried: training with gaps so that it relies less on the splice, other MERT layers.

Third-party tools and licences, and the few lines of `remove_vocals.py` that follow Demucs: see `NOTICE.md`.
