"""From the skeleton to a generation task: the guide (what the generator starts from), the canvas (what it keeps),
the noise map (how much it may change, every 0.05 s), the imposed drums, and the text prompts.
"""

from pathlib import Path

import numpy as np
import soundfile as sf

from audio import SR, level_db
from skeleton import CONTEXT_S, N2, beat_time, gate_end, load_array, write_json

OVERLAP_S = 1.0  # the generated region overlaps the kept context on each side
# guide, canvas and imposed drums share one scale so the loudest part peaks at 0.95
GUIDE_HEADROOM = 0.95
GAIN_LINE_CLIP_DB = 12.0  # the level-line correction stays within ±12 dB


def prompt_text(song):
    """The prompt sentence of one song, from the genre and instruments of its song.json."""
    if not song.genre or not song.instruments:
        raise SystemExit(
            f"no description (genre, instruments) for « {song.id} »: add them to its song.json"
        )
    return (
        f"TrackType: Music, VocalType: Instrumental, Genre: {song.genre}. "
        "A steady instrumental passage, no vocals. "
        f"Instruments: {', '.join(song.instruments.values())}. BPM: {song.tempo:.0f}."
    )


def guide_gain_line(folder, sk, before, zone, after):
    """The level line: the zone of the guide is put on a straight line in dB, from the level of the second before the
    exit to the level of B's intro (2 s from its first beat); after B's first beat, gain 1.
    0.5 s windows where the material changes (first bar, entry of B's loop), 2 s elsewhere.
    Writes sk<k>_guide_gain.npy and sk<k>_guide_line.json."""
    folder = Path(folder)
    k = sk["k"]
    info = sk["info"]
    tS = gate_end(info, sk.get("qS")) - 0.25
    iS = int(tS * SR)
    LA = level_db(before[-SR:])
    LB = level_db(np.concatenate([zone, after])[iS : iS + 2 * SR])

    bar = (info["Z_s"][1] - info["Z_s"][0]) / max(1.0, float(info.get("k", 2)))
    n = len(zone)
    qa = info.get("q_loop")
    ta = beat_time(np.asarray(info["Z_s"], float), int(qa)) if qa else None
    fine = [(0.0, bar)] + ([(ta - bar, ta + bar)] if ta else [])
    is_fine = lambda t: any(a <= t < b for a, b in fine)

    windows = sorted(
        [(i, SR // 2) for a, b in fine for i in range(max(0, int(a * SR)), int(b * SR), SR // 8)]
        + [
            (i, 2 * SR)
            for i in range(int(bar * SR), max(int(bar * SR) + 1, n - 2 * SR), SR // 2)
            if not is_fine((i + SR) / SR)
        ],
        key=lambda x: x[0] + x[1] / 2,
    )

    d, centres = [], []
    for i, w in windows:
        t = (i + w / 2) / SR
        if t >= tS:
            d.append(0.0)
        else:
            d.append(
                float(
                    np.clip(
                        LA + (LB - LA) * t / max(tS, 1e-3) - level_db(zone[i : i + w]),
                        -GAIN_LINE_CLIP_DB,
                        GAIN_LINE_CLIP_DB,
                    )
                )
            )
        centres.append(i + w // 2)

    g = (10 ** (np.interp(np.arange(n), centres, d) / 20)).astype(np.float32)
    g[iS:] = 1.0 if iS < n else g[iS:]
    np.save(folder / f"sk{k}_guide_gain.npy", g)
    write_json(
        dict(
            line_a_db=round(float(LA), 2),
            line_b_db=round(float(LB), 2),
            b_first_beat_s=round(float(tS), 3),
            gain_min_db=round(float(min(d)), 2),
            gain_max_db=round(float(max(d)), 2),
            gain_at_entry_db=round(float(d[0]), 2),
            gain_at_b_first_beat_db=round(float(20 * np.log10(g[max(0, min(iS, n) - 1)])), 2),
        ),
        folder / f"sk{k}_guide_line.json",
    )
    return g


def write_guides(folder, A, sk):
    """Guide = 14 s of A (no voice) + the zone (instrumental skeleton, then B up to the hand-over) on the level line
    + 14 s of B (no voice). Canvas = the same with the zone at zero. Float WAV files with one common scale.
    Returns (canvas, guide, scale, seconds, zone length s)."""
    folder = Path(folder)
    k = sk["k"]
    info = sk["info"]
    instr = load_array(folder, k, "instr")
    Bi = load_array(folder, k, "Bi")
    m = int(info["m_s"] * SR)
    nA = int(CONTEXT_S * SR)
    iA = int(info["tA"] * SR)

    before = (A.stems["drums"] + A.stems["bass"] + A.stems["other"])[iA - nA : iA]
    zone = np.concatenate([instr, Bi[:m]])
    after = Bi[m : m + nA]
    zone = zone * guide_gain_line(folder, sk, before, zone, after)[:, None]

    G = min(
        1.0,
        GUIDE_HEADROOM
        / max(
            float(np.abs(before).max()),
            float(np.abs(after).max()) + 1e-6,
            float(np.abs(zone).max()),
        ),
    )

    fc, fg = folder / f"sk{k}_canvas.wav", folder / f"sk{k}_guide.wav"
    sf.write(
        fc,
        np.clip(np.concatenate([before, np.zeros_like(zone), after]) * G, -1, 1),
        SR,
        subtype="FLOAT",
    )
    sf.write(fg, np.clip(np.concatenate([before, zone, after]) * G, -1, 1), SR, subtype="FLOAT")
    return fc, fg, G, (len(before) + len(zone) + len(after)) / SR, len(zone) / SR


def noise_map(task, sk, spec):
    """The noise level every 0.05 s from the start of the canvas (shape "N"): 0.10 outside the zone; a cosine rise
    to the peak (0.80) over one beat from A's exit; the peak over A's drums alone; 0.65 down to 0.30 over B's
    looped bar; 0.30 down to 0.10 from B's first beat to the end of the zone."""
    t = np.arange(0, task["seconds"] + 0.05, 0.05)
    z0, z1 = CONTEXT_S, CONTEXT_S + task["zone_s"]
    # times in s from the start of the canvas. tq_(q): quarter-beat q of the zone grid, from the zone start;
    # ts_: B's first beat; ta_: start of B's loop; u_: one unit; r_: length of the rise; hi_, lo_: peak and edge levels
    Z_ = [float(z) for z in sk["info"]["Z_s"]]
    nz = len(Z_) - 1
    qS_ = int(sk.get("qS") or 4 * nz)
    tq_ = (
        lambda q: Z_[min(q, 4 * nz) // 4]
        + (min(q, 4 * nz) % 4)
        * (Z_[min(min(q, 4 * nz) // 4 + 1, nz)] - Z_[min(q, 4 * nz) // 4])
        / 4
    )

    ts_ = CONTEXT_S + tq_(qS_)
    u_ = Z_[1] - Z_[0]
    r_ = 0.5 * u_
    hi_ = float(spec["peak"])
    lo_ = float(spec["edges"])
    qa_ = sk["info"].get("q_loop")
    ta_ = max(CONTEXT_S + tq_(int(qa_)), z0 + r_) if qa_ is not None else ts_
    if spec.get("rise_one_beat"):
        r_ = u_ / max(1.0, float(sk["info"].get("k", 2))) / 4

    c = np.full(len(t), lo_)
    m1 = (t >= z0) & (t < z0 + r_)
    c[m1] = lo_ + (hi_ - lo_) * (0.5 - 0.5 * np.cos(np.pi * (t[m1] - z0) / r_))
    c[(t >= z0 + r_) & (t < ta_)] = hi_

    if qa_ is not None:
        ah_, al_ = float(spec.get("loop_high", 0.65)), float(spec.get("loop_low", 0.30))
        m2 = (t >= ta_) & (t < ts_)
        lin_ = ah_ + (al_ - ah_) * (t[m2] - ta_) / max(ts_ - ta_, 1e-3)
        w_ = np.clip((t[m2] - ta_) / (0.25 * u_), 0, 1)
        c[m2] = hi_ + (lin_ - hi_) * (0.5 - 0.5 * np.cos(np.pi * w_))
        m3 = (t >= ts_) & (t <= z1)
        c[m3] = np.interp(t[m3], [ts_, max(z1, ts_ + 1e-3)], [al_, lo_])
    else:
        m2 = (t >= ts_) & (t < ts_ + 0.5 * u_) & (t <= z1)
        c[m2] = 0.30 + (hi_ - 0.30) * (0.5 + 0.5 * np.cos(np.pi * (t[m2] - ts_) / (0.5 * u_)))
        m3 = (t >= ts_ + 0.5 * u_) & (t <= z1)
        c[m3] = np.interp(t[m3], [ts_ + 0.5 * u_, max(z1, ts_ + 0.5 * u_ + 1e-3)], [0.30, lo_])

    return [round(float(x), 4) for x in c]


def make_task(folder, A, B, sk, seed, task_id, guide_files, settings=N2):
    """One task for generate.py. guide_files = write_guides(...)."""
    folder = Path(folder)
    fc, fg, G, seconds, L = guide_files
    k = sk["k"]
    task = dict(
        id=task_id,
        pair=f"{A.id}-{B.id}",
        seed=int(seed),
        seconds=seconds,
        overlap_s=OVERLAP_S,
        context_a_s=CONTEXT_S,
        zone_s=L,
        canvas=str(Path(fc).resolve()),
        guide=str(Path(fg).resolve()),
        sigma=0.5,
        scheme=settings["scheme"],
        scale=G,
        prompts={"A": prompt_text(A), "B": prompt_text(B), "J": prompt_text(B)},
    )

    task["noise_map"] = noise_map(task, sk, settings["noise_map"])
    task["sigma"] = max(task["noise_map"])

    fd = folder / f"sk{k}_drums_canvas.wav"

    # the skeleton's drums alone, same scale and same gain line as the guide
    if not fd.exists() or fd.stat().st_mtime < Path(fg).stat().st_mtime:
        drums = load_array(folder, k, "drums")
        nA_ = int(CONTEXT_S * SR)
        can = np.zeros((int(task["seconds"] * SR) + SR, 2), np.float32)
        L_ = min(len(drums), len(can) - nA_)
        can[nA_ : nA_ + L_] = drums[:L_] * task["scale"]
        gg_ = np.load(folder / f"sk{k}_guide_gain.npy")
        L2_ = min(L_, len(gg_))
        can[nA_ : nA_ + L2_] *= gg_[:L2_, None]
        sf.write(fd, np.clip(can, -1, 1), SR, subtype="FLOAT")

    task["impose"] = dict(
        steps=list(settings["impose"]["steps"]),
        drums=str(fd.resolve()),
        start_s=CONTEXT_S + settings["impose"]["start_after_s"],
        end_s=CONTEXT_S + sk["info"]["N"] / SR,
    )
    return task
