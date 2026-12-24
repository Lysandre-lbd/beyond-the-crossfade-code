"""Bar-by-bar grid of a passage of the medley or of a record.

For each bar: level of each stem (dB), share of the bar where the voice sings, median pitch of the voice, note of the bass,
closest chord (major and minor triads on the 12-note profile of bass + other), tempo, and number of words sung (not the words).

    python bar_grid.py <medley folder> <name> <start s> <end s>      →  analysis/bar_grid_<name>_<start>_<end>.json, and a printed table
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import STEMS, Medley, trusted_pitch  # noqa

# ---- settings
NOTES = ["C", "C♯", "D", "E♭", "E", "F", "F♯", "G", "A♭", "A", "B♭", "B"]
MARGIN_S = 4.0  # bar starts are taken up to 4 s outside the passage
PRESENT_DB = 20.0  # a stem is present, and the voice sings, within 20 dB of the stem's loud level
BASS_NOTE_DB = 25.0  # the bass note is read only when the bass is within 25 dB of its loud level
MIN_FRAMES = 5  # a pitch needs at least 5 frames in the bar
# chord templates: the three notes of each major and minor triad, normalised
TEMPLATES = []
for _root in range(12):
    for _suffix, _triad in (("", (0, 4, 7)), ("m", (0, 3, 7))):
        _v = np.zeros(12)
        _v[[(_root + k) % 12 for k in _triad]] = 1
        TEMPLATES.append((NOTES[_root] + _suffix, _v / np.linalg.norm(_v)))


def closest_chord(profile):
    """(name, cosine) of the triad closest to a 12-note profile."""
    c = profile - profile.min()
    n = np.linalg.norm(c)
    if n < 1e-6:
        return "-", 0.0
    s = [(float(c @ v / n), name) for name, v in TEMPLATES]
    s.sort(reverse=True)
    return s[0][1], s[0][0]


def db(x):
    return float(20 * np.log10(np.sqrt(np.mean(np.square(x))) + 1e-9)) if len(x) else -120.0


def grid(M, name, t0, t1, source="voice"):
    """([one dict per bar], {stem: loud level in dB})."""
    P = M.descriptors(name)
    W = M.words(name, source)
    d = P["bt_downbeats"]
    d = d[(d >= t0 - MARGIN_S) & (d <= t1 + MARGIN_S)]
    te = P["t_env"]
    tf, ff = trusted_pitch(P)
    tc = P["t_chroma"]
    tb = P["t_bass"]
    fb = P["f0_bass"]
    bt = P["bt_beats"]
    loud = {p: np.percentile(20 * np.log10(P[f"rms_{p}"] + 1e-9), 95) for p in STEMS}
    out = []
    for a, b in zip(d[:-1], d[1:]):
        if b < t0 or a > t1:
            continue
        k = (te >= a) & (te < b)
        levels = {p: round(db(P[f"rms_{p}"][k]), 1) for p in STEMS}
        vv = 20 * np.log10(P["rms_vocals"][k] + 1e-9)
        sung = float(np.mean(vv > loud["vocals"] - PRESENT_DB))
        h = ff[(tf >= a) & (tf < b)]
        h = h[~np.isnan(h)]
        voice = float(np.median(69 + 12 * np.log2(h / 440))) if len(h) >= MIN_FRAMES else None
        fbm = fb[(tb >= a) & (tb < b)]
        fbm = fbm[~np.isnan(fbm)]
        bass = (
            NOTES[int(round(np.median(69 + 12 * np.log2(fbm / 440)))) % 12]
            if len(fbm) >= MIN_FRAMES and levels["bass"] > loud["bass"] - BASS_NOTE_DB
            else "-"
        )
        in_bar = (tc >= a) & (tc < b)
        chord, quality = (
            closest_chord(np.median(P["chroma"][:, in_bar], axis=1)) if in_bar.any() else ("-", 0)
        )
        beats = int(((bt >= a - 0.05) & (bt < b - 0.05)).sum())
        out.append(
            dict(
                t0=round(float(a), 2),
                t1=round(float(b), 2),
                beats=beats,
                bpm=round(60 * beats / (b - a), 1),
                levels=levels,
                present={p: bool(levels[p] > loud[p] - PRESENT_DB) for p in levels},
                sung=round(sung, 2),
                voice_midi=round(voice, 1) if voice else None,
                bass=bass,
                chord=chord,
                chord_quality=round(quality, 2),
                words=sum(1 for w in W if a <= w[1] < b),
            )
        )
    return out, {p: round(float(v), 1) for p, v in loud.items()}


def main(folder, name, t0, t1):
    """Write and print the grid of file `name` between t0 and t1 (s)."""
    M = Medley(folder)
    bars, loud = grid(M, name, t0, t1)
    M.write(
        dict(name=name, t0=t0, t1=t1, loud_level_p95=loud, bars=bars),
        f"bar_grid_{name}_{int(t0)}_{int(t1)}.json",
    )
    print(f"{name} {t0:.0f}-{t1:.0f} s; loud levels (95th percentile): {loud}")
    print("   start   bpm voice drums  bass other |  sung pitch  bass chord      | words")
    for m in bars:
        cell = lambda p: f"{m['levels'][p]:5.0f}{'*' if m['present'][p] else ' '}"
        print(
            f" {m['t0']:7.2f} {m['bpm']:5.0f} {cell('vocals')}{cell('drums')}{cell('bass')}{cell('other')} |  {m['sung']:.2f}  {str(m['voice_midi'] or '-'):>5s}  {m['bass']:4s} {m['chord']:5s} {m['chord_quality']:.2f} | {m['words']}"
        )


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]))
