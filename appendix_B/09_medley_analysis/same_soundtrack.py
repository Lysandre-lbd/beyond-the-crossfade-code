"""Are the songs more alike in the medley than on their records?

Three measures on the accompaniment alone (drums + bass + other), on a passage where each song is settled with the full band:
  - timbre:  gap between the mean spectra (64 bands in dB, overall level removed), in dB;
  - tempo:   beats per minute (median beat interval, Beat This);
  - balance: level of the drums and of the bass relative to the rest.

    python same_soundtrack.py <medley folder> <zones.json>      →  analysis/same_soundtrack.json
    zones.json: {"medley": {"<record>": [start s, end s], ...}, "records": {"<record>": [start s, end s], ...}}   (see zones.example.json)
"""

import json
import sys
from pathlib import Path

import librosa
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import SR, Medley, rms_db  # noqa

BACKING = ("drums", "bass", "other")


def mean_spectrum(y):
    S = librosa.feature.melspectrogram(
        y=y, sr=SR, n_fft=2048, hop_length=1024, n_mels=64, fmax=11000
    )
    v = 10 * np.log10(S.mean(1) + 1e-10)
    return v - v.mean()


def describe(M, name, a, b):
    st = {p: M.stem(name, p)[int(a * SR) : int(b * SR)] for p in BACKING}
    bt = M.descriptors(name)["bt_beats"]
    bt = bt[(bt >= a) & (bt <= b)]
    bpm = 60 / np.median(np.diff(bt))
    return dict(
        spectrum=mean_spectrum(sum(st.values())),
        bpm=round(float(bpm), 1),
        drums_minus_other=round(rms_db(st["drums"]) - rms_db(st["other"]), 1),
        bass_minus_other=round(rms_db(st["bass"]) - rms_db(st["other"]), 1),
    )


def gap(u, v):
    return round(float(np.sqrt(np.mean((u - v) ** 2))), 2)


def main(folder, zones_file):
    M = Medley(folder)
    zones = json.load(open(zones_file))
    R = {o: describe(M, o, *zones["records"][o]) for o in M.records}
    C = {o: describe(M, M.name, *zones["medley"][o]) for o in M.records}
    numbers = lambda d: {k: v for k, v in d.items() if k != "spectrum"}
    res = dict(
        zones_medley=zones["medley"], zones_records=zones["records"], per_song={}, timbre_gaps_dB={}
    )
    for o in M.records:
        res["per_song"][o] = dict(
            record=numbers(R[o]),
            medley=numbers(C[o]),
            timbre_record_vs_medley_dB=gap(R[o]["spectrum"], C[o]["spectrum"]),
        )
        print(o, res["per_song"][o])
    for i, a in enumerate(M.records):
        for b in M.records[i + 1 :]:
            res["timbre_gaps_dB"][f"{a}-{b}"] = dict(
                records=gap(R[a]["spectrum"], R[b]["spectrum"]),
                medley=gap(C[a]["spectrum"], C[b]["spectrum"]),
            )
            print(a, b, res["timbre_gaps_dB"][f"{a}-{b}"])
    M.write(res, "same_soundtrack.json")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
