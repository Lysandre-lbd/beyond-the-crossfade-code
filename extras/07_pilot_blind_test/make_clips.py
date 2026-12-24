"""The clips of the pilot blind test: four systems on the same pairs, with the same cut points, zone length, clip
length and loudness.

  X  an 8 s equal-power crossfade from A's exit, built here from the four stems; B is shifted by less than one beat
     so that its first beat after the arrival falls on a beat of A. No tempo change, no gain on B.
  G, P, S  the render file, cut around its zone (S is read from its existing render).

Cut: 12 s of A, the zone, then as much of B as the S file has after its zone; same 1.5 s fade-out for all.
Level (--level): integrated loudness (ITU-R BS.1770) aligned on the highest target that keeps every peak ≤ −1 dBFS.

    python make_clips.py --config blind_test.example.json --songs work/songs --out work/blind_test/clips [--systems X S]
    python make_clips.py --config blind_test.example.json --out work/blind_test/clips --level
"""

import argparse
import json
from pathlib import Path

import librosa
import numpy as np
import pyloudnorm as pyln
import soundfile as sf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

# ---- settings
SR = 44100
BEFORE_S = 12.0  # real A before the zone in each clip
CROSSFADE_S = 8.0  # equal-power, as in 02_baselines
END_FADE_S = 1.5  # fade-out of the clip, the one the S files already have
START_FADE_S = 0.01
PEAK_LIMIT_DBFS = -1.0  # no peak over it after the loudness alignment
SYSTEMS = ("X", "G", "P", "S")
STEMS = ("drums", "bass", "other", "vocals")


def read_stereo(path):
    y, _ = librosa.load(str(path), sr=SR, mono=False)
    y = np.atleast_2d(y).T
    return y if y.shape[1] == 2 else np.repeat(y, 2, 1)


def song_mix(songs, song):
    """Sum of the four stems, cut to the shortest stem."""
    st = {
        k: sf.read(Path(songs) / song / "stems" / f"{k}.flac", dtype="float32", always_2d=True)[0]
        for k in STEMS
    }
    n = min(len(v) for v in st.values())
    return sum(st[k][:n] for k in STEMS).astype(np.float32)


def song_beats(songs, song, key):
    return np.asarray(np.load(Path(songs) / song / "beats.npz")[key], float)


def crossfade_clip(pair, songs, beats_key, after_s):
    """X: 12 s of A, then the 8 s equal-power crossfade from A's exit, then B to the end of the clip."""
    A, B = song_mix(songs, pair["A"]), song_mix(songs, pair["B"])
    ba, bb = song_beats(songs, pair["A"], beats_key), song_beats(songs, pair["B"], beats_key)
    tA, tB = pair["exit_s"], pair["arrival_s"]
    beat_A = ba[ba >= tA - 1e-3][0]
    beat_B = bb[bb >= tB - 1e-3][0]
    # B plays b_start + u, so that its beat beat_B falls on A's beat beat_A
    b_start = beat_B - (beat_A - tA)
    n_before, n_fade = int(BEFORE_S * SR), int(CROSSFADE_S * SR)
    i0 = int(round(tA * SR))
    u = np.arange(n_fade) / SR
    a_fade = A[i0 : i0 + n_fade] * np.cos(np.pi * u / (2 * CROSSFADE_S))[:, None]
    j0 = int(round(b_start * SR))
    n_b = int(round((pair["zone_s"] - CROSSFADE_S + after_s) * SR))
    b_fade = B[j0 : j0 + n_fade] * np.sin(np.pi * u / (2 * CROSSFADE_S))[:, None]
    y = np.concatenate([A[i0 - n_before : i0], a_fade + b_fade, B[j0 + n_fade : j0 + n_fade + n_b]])
    return y, dict(
        temps_A=round(float(beat_A), 3),
        temps_B=round(float(beat_B), 3),
        B_commence_a_s=round(float(b_start), 3),
        ecart_a_l_arrivee_s=round(float(b_start - tB), 3),
    )


def edges(y, already_faded=False):
    """10 ms fade-in; 1.5 s fade-out unless the file already has it."""
    y = y.copy()
    k = int(START_FADE_S * SR)
    y[:k] *= np.linspace(0, 1, k)[:, None]
    if not already_faded:
        m = int(END_FADE_S * SR)
        y[-m:] *= np.linspace(1, 0, m)[:, None]
    return y


def cut_render(r, n_total):
    """G, P or S: from 12 s before the zone, n_total samples."""
    y0 = read_stereo(r["file"])
    return y0[int((float(r["zone_start_s"]) - BEFORE_S) * SR) :][:n_total]


def build(config, songs, out, systems, beats_key):
    meta_f = out / "clips.json"
    meta = json.load(open(meta_f)) if meta_f.exists() else {}
    for name, pair in config["pairs"].items():
        s = pair["renders"]["S"]
        s_audio = read_stereo(s["file"])
        s_zone_end = float(s["zone_start_s"]) + pair["zone_s"]
        # what the S file has after its zone
        after_s = round(len(s_audio) / SR - s_zone_end, 3)
        n_total = int(round((BEFORE_S + pair["zone_s"] + after_s) * SR))
        for sy in systems:
            info = dict(paire=name, systeme=sy)
            if sy == "S":
                y = edges(
                    s_audio[int((float(s["zone_start_s"]) - BEFORE_S) * SR) :][:n_total],
                    already_faded=True,
                )
            elif sy == "X":
                y, d = crossfade_clip(pair, songs, beats_key, after_s)
                y = edges(y[:n_total])
                info.update(d)
            else:
                y = edges(cut_render(pair["renders"][sy], n_total))
                info.update(seed=pair["renders"][sy].get("seed"))
            if len(y) < n_total:
                info["complete_par_silence_s"] = round((n_total - len(y)) / SR, 2)
                y = np.concatenate([y, np.zeros((n_total - len(y), 2), np.float32)])
            info.update(
                duree_s=round(len(y) / SR, 3),
                zone_dans_extrait=[BEFORE_S, round(BEFORE_S + pair["zone_s"], 3)],
            )
            sf.write(out / f"{name}_{sy}_raw.wav", y.astype(np.float32), SR, subtype="FLOAT")
            meta[f"{name}_{sy}"] = info
    json.dump(meta, open(meta_f, "w"), indent=1, ensure_ascii=False)


def level(out):
    """Align the integrated loudness of all clips present (see the module docstring)."""
    meta_f = out / "clips.json"
    meta = json.load(open(meta_f))
    m = pyln.Meter(SR)
    Y = {}
    for k in meta:
        y, _ = sf.read(out / f"{k}_raw.wav", dtype="float32", always_2d=True)
        Y[k] = y
        meta[k]["sonie_lufs_avant"] = round(float(m.integrated_loudness(y)), 2)
        meta[k]["crete_dbfs_avant"] = round(float(20 * np.log10(np.abs(y).max() + 1e-12)), 2)
    target = min(
        meta[k]["sonie_lufs_avant"] + (PEAK_LIMIT_DBFS - meta[k]["crete_dbfs_avant"]) for k in meta
    )
    for k, y in Y.items():
        g = target - meta[k]["sonie_lufs_avant"]
        z = y * 10 ** (g / 20)
        sf.write(out / f"{k}.wav", z, SR, subtype="PCM_24")
        meta[k].update(
            gain_db=round(g, 2),
            sonie_lufs_apres=round(float(m.integrated_loudness(z)), 2),
            crete_dbfs_apres=round(float(20 * np.log10(np.abs(z).max())), 2),
        )
    json.dump(meta, open(meta_f, "w"), indent=1, ensure_ascii=False)
    print("target", round(target, 2), "LUFS")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--config", required=True)
    ap.add_argument("--songs", default=str(ROOT / "work/songs"))
    ap.add_argument("--out", default=str(ROOT / "work/blind_test/clips"))
    ap.add_argument("--systems", nargs="*", default=list(SYSTEMS))
    ap.add_argument("--beats-key", default="bt_beats", help="array of beat times in beats.npz")
    ap.add_argument(
        "--level", action="store_true", help="second pass: align the loudness of every clip present"
    )
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.level:
        level(out)
    else:
        build(json.load(open(a.config)), a.songs, out, a.systems, a.beats_key)


if __name__ == "__main__":
    main()
