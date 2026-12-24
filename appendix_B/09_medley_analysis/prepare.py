"""Basic descriptors of each file of a medley folder (the medley and its records). No file is compared with another here.

- voice pitch on the vocal stem by two independent trackers (pYIN, Melodia): a pitch is trusted later only where both agree;
- beats and bar starts (Beat This), and a second beat tracker (RhythmExtractor2013) kept as a cross-check;
- 12-note profile of the accompaniment (bass + other) and its tuning; pitch of the bass;
- level and onset strength of each stem and of the mix.

  python prepare.py <medley folder> [<name> ...]        →  <medley folder>/descriptors/<name>.npz
"""

import json
import sys
import time
from pathlib import Path

import essentia.standard as es
import librosa
import numpy as np
import soundfile as sf
from beat_this.inference import File2Beats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import STEMS  # noqa

# ---- settings
SR = 22050  # everything here is computed at 22.05 kHz, except Melodia and the second beat tracker (44.1 kHz)
HOP_F0 = 512  # voice pitch every 23.2 ms
HOP_CHROMA = 2048  # 12-note profile every 92.9 ms
HOP_ENV = 512  # levels and onsets every 23.2 ms
VOICE_HZ = (98.0, 1175.0)  # range searched for the voice (G2 to D6)
BASS_HZ = (32.0, 330.0)  # range searched for the bass
BEAT_CHECKPOINT = "final0"  # Beat This checkpoint, without the DBN post-processing


def mono(path, sr):
    y, s = sf.read(path, dtype="float32", always_2d=True)
    y = y.mean(1)
    return librosa.resample(y, orig_sr=s, target_sr=sr) if s != sr else y


def describe(folder, name, beat_tracker):
    stems_dir = folder / "stems" / name
    wav = folder / "wav" / f"{name}.wav"
    d = {}
    st = {p: mono(stems_dir / f"{p}.flac", SR) for p in STEMS}
    length = min(len(v) for v in st.values())
    st = {p: v[:length] for p, v in st.items()}
    d["duration"] = length / SR
    # voice pitch, tracker 1: pYIN
    f0, _, prob = librosa.pyin(
        st["vocals"],
        fmin=VOICE_HZ[0],
        fmax=VOICE_HZ[1],
        sr=SR,
        frame_length=2048,
        hop_length=HOP_F0,
        fill_na=np.nan,
    )
    d["f0_pyin"] = f0.astype(np.float32)
    d["f0_pyin_prob"] = prob.astype(np.float32)
    d["t_f0"] = (np.arange(len(f0)) * HOP_F0 / SR).astype(np.float32)
    # tracker 2: Melodia, on the vocal stem at 44.1 kHz, brought onto the same time grid
    v44 = mono(stems_dir / "vocals.flac", 44100)
    pm, cm = es.PredominantPitchMelodia(
        frameSize=2048,
        hopSize=128,
        sampleRate=44100,
        minFrequency=VOICE_HZ[0],
        maxFrequency=VOICE_HZ[1],
        guessUnvoiced=False,
    )(es.EqualLoudness()(v44))
    tm = np.arange(len(pm)) * 128 / 44100
    idx = np.clip(np.searchsorted(tm, d["t_f0"]), 0, len(pm) - 1)
    f0m = pm[idx].astype(np.float32)
    f0m[f0m <= 0] = np.nan
    d["f0_melodia"] = f0m
    d["f0_melodia_conf"] = cm[idx].astype(np.float32)
    # beats, tracker 1: Beat This, on the mix
    b, db = beat_tracker(str(wav))
    d["bt_beats"] = np.asarray(b, np.float32)
    d["bt_downbeats"] = np.asarray(db, np.float32)
    # tracker 2: RhythmExtractor2013, on the mix at 44.1 kHz
    bpm, be, conf, _, _ = es.RhythmExtractor2013(method="multifeature")(mono(wav, 44100))
    d["es_beats"] = np.asarray(be, np.float32)
    d["es_bpm"] = float(bpm)
    d["es_conf"] = float(conf)
    # 12-note profile of the accompaniment (bass + other), on its harmonic part, at its own tuning
    acc = st["bass"] + st["other"]
    d["tuning"] = float(librosa.estimate_tuning(y=acc, sr=SR))
    d["chroma"] = librosa.feature.chroma_cqt(
        y=librosa.effects.harmonic(acc, margin=2.0),
        sr=SR,
        hop_length=HOP_CHROMA,
        bins_per_octave=36,
        tuning=d["tuning"],
    ).astype(np.float32)
    d["t_chroma"] = (np.arange(d["chroma"].shape[1]) * HOP_CHROMA / SR).astype(np.float32)
    # pitch of the bass
    fb, _, pb = librosa.pyin(
        st["bass"],
        fmin=BASS_HZ[0],
        fmax=BASS_HZ[1],
        sr=SR,
        frame_length=4096,
        hop_length=1024,
        fill_na=np.nan,
    )
    d["f0_bass"] = fb.astype(np.float32)
    d["f0_bass_prob"] = pb.astype(np.float32)
    d["t_bass"] = (np.arange(len(fb)) * 1024 / SR).astype(np.float32)
    # level and onsets of each stem, and of the mix
    for p in STEMS:
        d[f"rms_{p}"] = librosa.feature.rms(y=st[p], frame_length=2048, hop_length=HOP_ENV)[
            0
        ].astype(np.float32)
        d[f"att_{p}"] = librosa.onset.onset_strength(y=st[p], sr=SR, hop_length=HOP_ENV).astype(
            np.float32
        )
    mix = sum(st.values())
    d["rms_mix"] = librosa.feature.rms(y=mix, frame_length=2048, hop_length=HOP_ENV)[0].astype(
        np.float32
    )
    d["att_mix"] = librosa.onset.onset_strength(y=mix, sr=SR, hop_length=HOP_ENV).astype(np.float32)
    d["t_env"] = (np.arange(len(d["rms_mix"])) * HOP_ENV / SR).astype(np.float32)
    return d


def main(folder, names):
    folder = Path(folder)
    cfg = json.load(open(folder / "names.json"))
    names = names or list(cfg["records"]) + [cfg["medley"]]
    out = folder / "descriptors"
    out.mkdir(parents=True, exist_ok=True)
    beat_tracker = File2Beats(checkpoint_path=BEAT_CHECKPOINT, device="cpu", dbn=False)
    for name in names:
        t0 = time.time()
        d = describe(folder, name, beat_tracker)
        np.savez_compressed(out / f"{name}.npz", **d)
        print(
            f"{name}: {d['duration']:.0f} s, {len(d['bt_beats'])} beats (Beat This), {len(d['es_beats'])} (Essentia, {d['es_bpm']:.1f}), "
            f"voice voiced {np.mean(~np.isnan(d['f0_pyin'])) * 100:.0f} % (pYIN) {np.mean(~np.isnan(d['f0_melodia'])) * 100:.0f} % (Melodia), {time.time() - t0:.0f} s",
            flush=True,
        )


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
