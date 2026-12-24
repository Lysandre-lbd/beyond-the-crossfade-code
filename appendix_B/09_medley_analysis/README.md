# 09_medley_analysis: a concert medley compared with its studio recordings

A side study, not in the report, except for one remark of Sec. 4.6: professionals pick songs that already share tempo and key. Nothing is generated here and nothing is listened to. **Only one medley was analysed** (Song 28, Song 29 and Song 30; 567 s; three junctions): what follows are hypotheses drawn from one performance. The medley and the three recordings are separated into stems, and every threshold is set on the recordings alone before the medley is read.

## How to run

Build `work/medleys/<medley>/` with `names.json` (`{"medley": "medley", "records": ["song28", "song29", "song30"]}`), `wav/<name>.wav` (the full mix of the medley and of each recording, 44.1 kHz stereo) and `stems/<name>/{vocals,drums,bass,other}.flac` (written by `00_data/prepare_song.py`, which we called with `--demucs-call raw`). Two packages are not in `requirements.txt`: `essentia` for `prepare.py`, and `mlx-whisper` (Apple Silicon) for `transcribe.py`. Then, from this folder (`common.py` holds the shared tools):

```bash
F=../../work/medleys/<medley>
python prepare.py $F                         # pitch, beats, 12-note profile, levels of each file → $F/descriptors/   (about 1 min per file on a CPU)
python transcribe.py $F --language en        # word timestamps on the voice and on the mix → $F/words/
python calibrate.py $F                       # thresholds, on the recordings alone
python lyrics_map.py $F                      # where each song sits, by its words → $F/analysis/lyrics_map.json
python accompaniment_map.py $F               # the same by the 12-note profile of bass + other, on windows of 32 beats → analysis/accompaniment_map.json
python provenance.py $F                      # each stem: same recording or played again → analysis/provenance.json
python bar_grid.py $F medley 0 567           # level of each stem, voice, tempo, bar by bar → analysis/bar_grid_medley_0_567.json   (name, start s, end s)
python chord_blocks.py $F                    # whose chords, by blocks of 4 bars → analysis/chord_blocks.json
python junctions.py $F bar_grid_medley_0_567.json      # three instants per junction, by written rules → analysis/junctions.json
python same_soundtrack.py $F zones.example.json        # timbre, tempo and balance, recordings against medley → analysis/same_soundtrack.json
python tables.py $F                          # → results/appendix_B/09_medley_analysis/*.csv   (numbers only: no lyrics, no chord names)
```

Two settings were chosen for this medley and must be checked on another one: the zones of `zones.example.json` (for each song, a passage of the medley and one of the recording where the full band plays), and the bar lengths that count as a regular pulse in `chord_blocks.py` (1.9 to 3.3 s).

## What we found

The measured values are in `results/appendix_B/09_medley_analysis/`; times are rounded to 5 s here.

- **The medley reuses no sound of the recordings.** 20 comparisons of 20 (5 passages × 4 stems) are "played again": onset correlation 0.08 to 0.38, where the same recording gives 0.5 or more (`provenance.csv`).
- **The two maps agree.** The lyrics give 10 runs attributed to a recording (6 sure, 4 probable) over 698 words; the accompaniment map names the same songs on the 40 windows of 100 where it is above its threshold.
- **The songs were brought together before the junctions.** Tempo: 88 to 125 beats per minute on the recordings, 91 to 97 in the medley. Pitch: no song is transposed in the body of the medley. Sound: the timbre gap between two songs falls from 3.2–4.9 dB to 2.1–2.7 dB (`same_soundtrack_timbre.csv`).
- **Junction 1 (Song 28 → Song 29, near 195 s) leaves at the end of the bridge**, at 76 % of the recording, and enters by the introduction of the next song. The drums stop about 2.5 s before its first beat and stay silent for 7 bars. No drum roll, no riser, no filter sweep, no two voices at once.
- **Junction 1 is prepared about 50 s earlier.** Under the voice of Song 28, three blocks of 4 bars resemble the chords of Song 29 at 0.91 to 0.94, against 0.49 to 0.52 for Song 28 itself (`chord_blocks.csv`). The measure cannot say whether this is wanted.
- **Junction 2 is a stop**, then about 75 s almost without the band. **Junction 3 is a return** to Song 29, sung 5 semitones lower (probable only). The three instants of each junction are in `junctions.csv`.

Limits:

- Boundaries from the lyrics alone are right to 5–8 s (measured on a test medley built from the recordings), so the junction instants come from the levels of the stems. The accompaniment map does not place a rearranged song.
- "Played again" only means that what dominates the stem is not the recording: a recording 6 dB under other music is not found.
- Of the hypotheses written before the analysis, three were wrong: how the next song is announced, which song returns at the end, how the judge of `01_judge` would rate the junction.

## What went into the main system

- **Choosing songs that go together.** Of 552 ordered pairs of the 24 dance-floor songs, 6 are ready at the threshold written in advance (tempo within 4 %, 12-note profiles correlated at 0.60 or more), and 12 with a broader one (8 %, 0.45): the notes are what is rare, not the tempo. Counted by [`10_choosing/pair_ready.py`](../../10_choosing/pair_ready.py).
- **Leaving at the end of a bridge**, added to the exits tried by `10_choosing`. The voice still sings at the end of the bridge in 8 of our 12 songs that have one.
- The band that withdraws before B was tried without gain (`appendix_B/12_arrival_in_b`). The full system failed on the medley's own pairs: 0 render of 48 passed the gates of `11_selection`, at the same instants whatever the seed ([`skeleton_decides_not_seed.md`](../../results/10_choosing/skeleton_decides_not_seed.md)).

Third-party tools and licences: see `NOTICE.md`. Essentia is under AGPL-3.0; it is only imported, in `prepare.py`.
