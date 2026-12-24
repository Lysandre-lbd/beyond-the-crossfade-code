# 08_concert_drummer: a concert drummer laid over a song

A side study, not in the report. No generative model is used: a recorded drum kit is laid over one song, already separated into four stems, and played by rules:

1. **Follow.** Every attack of the drum stem is sorted into kick, snare or hi-hat by its energy in three bands; one kit sample is laid on it, at its relative level.
2. **Bass leak.** An attack that is almost pure low end (more than 80 % below 150 Hz, less than 5 % of mid) is bass that leaked into the drum stem. It is skipped.
3. **Accents.** A snare on the three strongest syllables of each line marked as known, when the syllable falls within 40 ms of a sixteenth.
4. **Changes with the song.** 5 dB louder when the voice stops, a build-up before the first chorus, an open hi-hat during choruses.
5. **Liberties**, by a degree from 0 to 3: breaks before section changes and in the silences of the voice, rim clicks in the verses. Degree 0 is rules 1 to 4 alone; degree 2 is the one we kept. The breaks are drawn with a fixed seed per song.
6. **Balance.** The voice is brought forward (+3 dB shelf above 2.5 kHz, then up to +6 dB), the kit sits 4 to 6 dB over the song's drums, the rest keeps its level.

## Files

| File | What it does |
|---|---|
| `hits.py` | the hit table of the drum stem: time, kind, peak of every attack |
| `kit.py` | unpacks the kit, says which samples play which stroke |
| `balance.py` | where the voice sings, drums against voice in 300–4,000 Hz, the voice shelf |
| `drummer.py` | the six rules |
| `run_song.py` | the two forms (excerpt, whole song), loudness, limiter, measures |
| `tables.py` | gathers the measures as CSV tables |
| `config.example.json` | an example excerpt (a made-up song, `my_song`) to copy and fill in |

## How to run

From the repository root, with `ffmpeg` installed and the song folder `work/songs/<id>/` written by `00_data`. The kit is audio and is not shipped: download `AcousticKitTwoHanded.xrni` (18.8 MB, CC0) from https://files.renoise.com/forum/downloads/Instruments/Crash_noise_division-Acoustic_Kit_Two_Handed/ (SHA-256 of our file: `ded1e903e6c7f22e2dd7dac5e8ef0e65e3dc5c373c8072d26a4f55842cf4a8d4`).

```bash
python appendix_B/08_concert_drummer/kit.py <path to AcousticKitTwoHanded.xrni>                           # once → work/kits/acoustic_kit_two_handed/ (55 WAV files)
python appendix_B/08_concert_drummer/hits.py work/songs/<id>                                              # → work/08_concert_drummer/<id>/hits.json
python appendix_B/08_concert_drummer/run_song.py excerpt work/songs/<id> my_config.json --degrees 0 1 2 3  # → excerpt_degree<k>.wav, excerpt.json
python appendix_B/08_concert_drummer/run_song.py song work/songs/<id>                                      # → drummer_layer.wav, whole_song.json
python appendix_B/08_concert_drummer/tables.py                                                             # → results/appendix_B/08_concert_drummer/*.csv
```

- `my_config.json`: copy `config.example.json` and replace `my_song` by the song id. Give the start and the end of the excerpt (two bar starts), each section change inside it with the label of the section that starts there (`chorus`, `verse` and `pre-chorus` are read), and the section the excerpt starts in.
- Optional accents: `work/songs/<id>/known_lines.json` as `{"times_s": [62.4, 71.9]}`, the times where the known lines start. Without it the drummer plays no accent.
- `excerpt` writes 30 to 48 s of the mix at −16 LUFS, which is what we graded (degree 2 only without `--degrees`). `song` writes the drummer alone over the whole song, in 32-bit float: a stem to mix, its peaks go above 1. Under a minute per song on a CPU.

## What we found

Grades are by one of us, one listening per page, blind, at equal loudness: [`results/appendix_B/08_concert_drummer/ratings.md`](../../results/appendix_B/08_concert_drummer/ratings.md). The measures are in `hits.csv`, `excerpts.csv` and `whole_songs.csv` next to it. The breaks are drawn from the song's working id, so the degrees 1 to 3 of `excerpts.csv` and `whole_songs.csv` are those of the ids the songs had when we ran the study: a rerun under other ids draws other breaks and gives other values there (degree 0 and `hits.csv` do not depend on the draw).

- **Right and "concert" on 3 songs of 3** (Song 03, Song 05, Song 17) with rules 1 to 3. The song alone, hidden on the same page, was "concert" on 0 of 2.
- **Degree 2 was kept by a rule written before the listening.** Rightness is 5 / 5 / 5 at degree 2. Mean wildness is 2.00, 2.00, 2.67 and 3.33 for degrees 0 to 3, where 3 is "just right": degrees 2 and 3 are equally close and the rule takes the tamer one. The right degree depends on the song.
- **In the interludes, the render without drummer was preferred on 6 pages of 7** (the drummer laid over A, the interlude and B, in four ways, on three pairs), and on 9 of 10 with three later pages. Our adoption rule, preferred on 2 pairs of 3, was met by no trial. The code of these trials is not shipped; their results are in section 3 of `ratings.md`.
- Limits: one listener, and the same file moves by one to two points from one page to the next.
