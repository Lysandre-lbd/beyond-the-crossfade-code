"""The low reference of the judge (report section 4.2): a plain crossfade of the same two songs, for every rated render.

1. Alignment: tA (instant of A at the zone start) and tB (instant of B at the zone end) are found by normalised
   cross-correlation of the render against the real songs. Under a peak correlation of 0.5 on either side, no crossfade.
2. Crossfade, on the stems without the voice: 14 s of A, then a zone of the same length where A fades out (cosine)
   and B fades in (sine) so as to be at tB at its end, then 14 s of B. No tempo or key matching.
3. With --encode, the judge encodes each crossfade (judge_windows.py).

    python crossfade_reference.py --inventory rated_renders.json --songs work/songs --out alignment.json [--encode --weights W --codes DIR]
"""

import argparse
import json
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[0]

# ---- settings
SR = 44100
ALIGN_SR = 11025  # alignment rate
CONTEXT_S = 14.0  # real A before and real B after the zone in the crossfade file
MIN_QUALITY = 0.5  # peak correlation needed on both sides
STEMS = ("drums", "bass", "other", "vocals")
STEMS_NO_VOICE = ("drums", "bass", "other")

_MONO = {}


def stem_path(songs, song, stem):
    return Path(songs) / song / "stems" / f"{stem}.flac"


def song_mono(songs, song):
    """Sum of the four stems, mono, at 11,025 Hz (kept in memory)."""
    if song not in _MONO:
        x = None
        for p in STEMS:
            y, _ = sf.read(stem_path(songs, song, p), dtype="float32", always_2d=True)
            y = y.mean(1)
            x = y if x is None else x[: len(y)] + y[: len(x)]
        _MONO[song] = librosa.resample(x, orig_sr=SR, target_sr=ALIGN_SR).astype(np.float32)
    return _MONO[song]


def locate(template, track):
    """Position (s) of the template in the track, and the normalised correlation at the peak (running sums)."""
    g = template - template.mean()
    n = len(g)
    c = fftconvolve(track, g[::-1], mode="valid")
    c1 = np.concatenate([[0.0], np.cumsum(track.astype(np.float64))])
    c2 = np.concatenate([[0.0], np.cumsum(track.astype(np.float64) ** 2)])
    s1, s2 = c1[n:] - c1[:-n], c2[n:] - c2[:-n]
    e = np.sqrt(np.maximum(s2 - s1**2 / n, 1e-12))
    r = c / (e * np.linalg.norm(g) + 1e-12)
    k = int(np.argmax(r))
    return k / ALIGN_SR, float(r[k])


def align(render_audio, zone_start, zone_end, a, b, songs):
    """tA (A at the zone start) and tB (B at the zone end), with their peak correlations."""
    y, _ = librosa.load(render_audio, sr=ALIGN_SR, mono=True)
    pa, qa = locate(
        y[int((zone_start - 12) * ALIGN_SR) : int((zone_start - 1) * ALIGN_SR)], song_mono(songs, a)
    )
    end = min(len(y) / ALIGN_SR - 2.0, zone_end + 8.5)
    pb, qb = locate(y[int((zone_end + 0.5) * ALIGN_SR) : int(end * ALIGN_SR)], song_mono(songs, b))
    return dict(
        tA=round(pa + 12, 3),
        qualite_A=round(qa, 3),
        tB=round(pb - 0.5, 3),
        qualite_B=round(qb, 3),
        Lz=round(zone_end - zone_start, 3),
    )


def stems_without_voice(songs, song, t0, t1):
    """drums + bass + other of a song between t0 and t1 (s), stereo 44.1 kHz; zeros outside the song."""
    n = int(round((t1 - t0) * SR))
    out = np.zeros((n, 2), np.float32)
    a = int(round(t0 * SR))
    for p in STEMS_NO_VOICE:
        with sf.SoundFile(stem_path(songs, song, p)) as f:
            d0, d1 = max(0, a), min(f.frames, a + n)
            if d1 <= d0:
                continue
            f.seek(d0)
            y = f.read(d1 - d0, dtype="float32", always_2d=True)
            if y.shape[1] == 1:
                y = np.repeat(y, 2, 1)
            out[d0 - a : d1 - a] += y[:, :2]
    return out


def crossfade(songs, a, tA, b, tB, zone_len):
    """The plain crossfade: (stereo 44.1 kHz, zone start, zone end) in s of the file."""
    total = CONTEXT_S + zone_len + CONTEXT_S
    n = int(round(total * SR))
    t = np.arange(n) / SR
    ya = stems_without_voice(songs, a, tA - CONTEXT_S, tA - CONTEXT_S + total)
    b_at_file_start = tB - (CONTEXT_S + zone_len)  # B is at tB at the end of the zone
    yb = stems_without_voice(songs, b, b_at_file_start, b_at_file_start + total)
    # zone start, or later if B has too little sound before tB
    b_enters = max(CONTEXT_S, CONTEXT_S + zone_len - tB)
    ga = np.where(
        t < CONTEXT_S,
        1.0,
        np.where(
            t < CONTEXT_S + zone_len,
            np.cos(0.5 * np.pi * np.clip((t - CONTEXT_S) / zone_len, 0, 1)),
            0.0,
        ),
    )
    gb = np.where(
        t < b_enters,
        0.0,
        np.where(
            t < CONTEXT_S + zone_len,
            np.sin(
                0.5
                * np.pi
                * np.clip((t - b_enters) / max(CONTEXT_S + zone_len - b_enters, 1e-3), 0, 1)
            ),
            1.0,
        ),
    )
    return (ya * ga[:, None] + yb * gb[:, None]).astype(np.float32), CONTEXT_S, CONTEXT_S + zone_len


def crossfade_key(r):
    return f"fondu_{r['paire'][0]}_{r['tA']:.1f}_{r['paire'][1]}_{r['tB']:.1f}_{r['Lz']:.1f}"


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--inventory",
        required=True,
        help="list of renders: md5, audio, debut_zone_s, fin_zone_s, paire [A, B]",
    )
    ap.add_argument("--songs", default=str(ROOT / "work/songs"))
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--encode", action="store_true", help="also encode each distinct crossfade with the judge"
    )
    ap.add_argument("--weights")
    ap.add_argument("--codes")
    ap.add_argument("--tmp", default=str(ROOT / "work/tmp_crossfade.wav"))
    a = ap.parse_args()
    out = []
    for c in json.load(open(a.inventory)):
        r = dict(
            md5=c["md5"],
            paire=c.get("paire"),
            debut_zone_s=c["debut_zone_s"],
            fin_zone_s=c["fin_zone_s"],
        )
        out.append(r)
        if not r["paire"]:
            r["echec"] = "unknown pair"
            continue
        try:
            r.update(
                align(
                    c["audio"],
                    c["debut_zone_s"],
                    c["fin_zone_s"],
                    r["paire"][0],
                    r["paire"][1],
                    a.songs,
                )
            )
        except Exception as e:
            r["echec"] = repr(e)
    distinct = {}
    for r in out:
        if r.get("qualite_A", 0) >= MIN_QUALITY and r.get("qualite_B", 0) >= MIN_QUALITY:
            r["cle_fondu"] = crossfade_key(r)
            distinct.setdefault(r["cle_fondu"], r)
    json.dump(out, open(a.out, "w"), indent=1, ensure_ascii=False)
    print(len(distinct), "distinct crossfades")
    if not a.encode:
        return
    from judge_windows import WindowEncoder

    enc = WindowEncoder(a.weights, a.codes)
    for k, r in distinct.items():
        y, zs, ze = crossfade(a.songs, r["paire"][0], r["tA"], r["paire"][1], r["tB"], r["Lz"])
        sf.write(a.tmp, y, SR, subtype="PCM_16")
        enc.render(
            a.tmp, k, extra=[zs, zs - 8, round(ze, 3), round(ze - 8, 3)], remove_vocals=False
        )
        Path(a.tmp).unlink()


if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    main()
