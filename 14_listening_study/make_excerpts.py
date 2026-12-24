"""The excerpts of the online listening study, at equal length within a group, and their key.

  v2  Every excerpt of a group (one pair) has the same geometry: 5 s of A, the exit, the transition, the arrival, then real B
      up to the common length D = 5 s + L + 6 s (L: zone length of the group's full-system render). C, X, X+ come from
      reference_transitions.py; generated systems are cut from the selected render (11_selection).
      One loudness for all (-16 LUFS, lowered if a peak would pass -1 dBFS), mp3 256 kb/s.
      Variety rule: two excerpts of a group whose mel spectrograms correlate at >= 0.94 are near-duplicates; the
      lower-priority one leaves (PRIORITY). Names, group numbers and the repeated excerpt are drawn at random.
  v3  (the version used in the study) C, X and X+ move their transition to the moment where the group's full-system interlude
      changes style, +/- 1.5 s at random. Every excerpt gains 4 s of real B. Generated excerpts: same render, start and gain.

Outputs: <out>/excerpts/*.mp3 and key.json (never shared while the study is online), manifest.json, controls.json,
excerpts.csv (clip table for 13_metrics).

    python make_excerpts.py v2 --design study_design.json --songs <songs> --pairs <pairs> --renders renders.json --out <folder>
    python make_excerpts.py v3 --design study_design.json --songs <songs> --renders renders.json --v2-key <v2>/key.json \
                                  --style-change style_change.json --out <folder>
"""

import argparse
import csv
import json
import secrets
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reference_transitions as RT  # noqa
from song import Song  # noqa

# ---- settings
SR = 44100
# v2: 5 s of A before the exit, 6 s of B after the arrival; the grade can be given from 4 s after the arrival
BEFORE_S, AFTER_S, UNLOCK_AFTER_S = 5.0, 6.0, 4.0
TARGET_LUFS, PEAK_DBFS, FLOOR_LUFS = -16.0, -1.0, -20.0
VARIETY_THRESHOLD = 0.94  # near-duplicate threshold of the pipeline
FADE_IN_S, FADE_OUT_S = 0.02, 1.0
# references are first built with 8 s after, to measure the transition length T
REF_BUILD_AFTER_S = 8.0
RENDER_CONTEXT_S = 14.0  # the full-system render starts 14 s before the zone (06_full_system)
V3_JITTER_S = 1.5  # v3: random offset around the style change
V3_EXTRA_B_S = 4.0  # v3: 4 s more of real B at the end of every excerpt
V3_MIN_START_S = 1.0  # v3: a reference never starts its transition before 1 s
MP3 = ["-c:a", "libmp3lame", "-b:a", "256k", "-ar", str(SR)]
NAME_LETTERS = list("abcdefghjkmnpqrstuvwxyz23456789")
PRIORITY = ["X", "final", "G", "F2", "S", "C", "Xplus"]  # kept first -> removed first
REFERENCES = ("C", "X", "Xplus")


# ---- small helpers
def read_audio(path):
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    assert sr == SR, (path, sr)
    return y


def decode(path):
    d = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "2", "-ar", str(SR), "-"],
        capture_output=True,
        check=True,
    ).stdout
    return np.frombuffer(d, np.float32).reshape(-1, 2).copy()


def edges(y):
    a, b = int(FADE_IN_S * SR), int(FADE_OUT_S * SR)
    y = y.copy()
    y[:a] *= np.linspace(0, 1, a)[:, None]
    y[-b:] *= np.linspace(1, 0, b)[:, None]
    return y


def mel(y, t0, t1):
    """log-mel (48 bands, 22.05 kHz) of the mono mix between t0 and t1."""
    import librosa

    z = librosa.resample(y[int(t0 * SR) : int(t1 * SR)].mean(1), orig_sr=SR, target_sr=22050)
    return np.log(librosa.feature.melspectrogram(y=z, sr=22050, n_mels=48) + 1e-8)


def corr(a, b):
    """correlation of two log-mels over their common length."""
    n = min(a.shape[1], b.shape[1])
    return round(float(np.corrcoef(a[:, :n].ravel(), b[:, :n].ravel())[0, 1]), 3)


def peak_db(y):
    return 20 * np.log10(np.abs(y).max() + 1e-12)


def write_mp3(audio, path, tmp):
    sf.write(tmp, audio, SR, subtype="FLOAT")
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(tmp), "-map_metadata", "-1", *MP3, str(path)],
        check=True,
    )
    tmp.unlink()


class Names:
    """Neutral file names drawn at random, never one already used."""

    def __init__(self, rng, used):
        self.rng, self.used = rng, set(used)

    def __call__(self):
        while True:
            n = "clip_" + "".join(self.rng.choice(NAME_LETTERS, 5)) + ".mp3"
            if n not in self.used:
                self.used.add(n)
                return n


def avoided_names(folders):
    """names already used by earlier versions of the study (never reuse a name a listener may have seen)."""
    return [f.name for d in (folders or []) for f in Path(d).glob("clip_*.mp3")]


def load_design(path):
    d = json.load(open(path))
    groups = {int(g): v for g, v in d["groups"].items()}
    families = {k: tuple(v) for k, v in d["families"].items()}
    return groups, families


def is_final(groups, g, system):
    # Ours in group 1 is S (same code as F1 on that pair, one model only).
    return system == groups[g]["recipe"] or (g == 1 and system == "S")


def rank(groups, g, system):
    return PRIORITY.index("final") if is_final(groups, g, system) else PRIORITY.index(system)


def variety_rule(audio, groups, g, t0, t1):
    """Drop the lower-priority excerpt of the closest pair until no mel correlation is >= 0.94; returns (remaining pairs, removals)."""
    systems = list(audio)
    mels = {s: mel(audio[s], t0, t1) for s in systems}
    pairs = [
        dict(a=a, b=b, r=float(corr(mels[a], mels[b])))
        for i, a in enumerate(systems)
        for b in systems[i + 1 :]
    ]
    removed = []
    while True:
        high = [v for v in pairs if v["r"] >= VARIETY_THRESHOLD]
        if not high:
            break
        v = max(high, key=lambda v: v["r"])
        leaving = max((v["a"], v["b"]), key=lambda s: rank(groups, g, s))
        removed.append(
            dict(
                system=leaving,
                duplicate_of=v["a"] if leaving == v["b"] else v["b"],
                r=round(v["r"], 3),
            )
        )
        audio.pop(leaving)
        pairs = [w for w in pairs if leaving not in (w["a"], w["b"])]
    return pairs, removed


def reference_audio(system, A, B, tA, tB, start_s, length_s):
    """A reference (C, X, X+) whose transition starts at start_s in the excerpt, padded with B to length_s."""
    f = RT.TRANSITIONS[system]
    _, info0 = f(A, B, tA, tB, before=start_s, after=REF_BUILD_AFTER_S)
    T = info0["zone_end_s"] - info0["zone_start_s"]
    after = float(np.ceil((length_s - start_s - T + 0.05) * 100) / 100)
    y, info = f(A, B, tA, tB, before=start_s, after=after)
    return y[: int(round(length_s * SR))], info, T


def songs_of(songs_dir, g, groups):
    G = groups[g]
    return Song(Path(songs_dir) / G["A"]), Song(Path(songs_dir) / G["B"])


# ---- v2
def v2_references(g, G, A, B, place, D):
    """C, X, X+ of the group at length D: 5 s of A, the unchanged transition, then the rest of B."""
    tA, tB = float(place["exit_s"]), float(place["arrival_s"])
    out = {}
    for s in REFERENCES:
        if s not in G["systems"]:
            continue
        y, info, T = reference_audio(s, A, B, tA, tB, BEFORE_S, D)
        assert len(y) == int(round(D * SR)), (s, len(y) / SR, D)
        out[s] = dict(
            audio=y,
            zone=(BEFORE_S, BEFORE_S + T),
            arrival=BEFORE_S + T,
            info=dict(
                transition_s=round(T, 3),
                **{
                    k: v
                    for k, v in info.items()
                    if k in ("tempo", "max_stretch_pct", "tempo_gap_pct")
                },
            ),
            rules=RT.placement_rules(A, B, tA, tB, info, s),
            seed=None,
            choice_rule="deterministic (no seed)",
            detail={},
        )
    return out, tA, tB


def v2_generated(g, G, s, renders, D):
    """The excerpt of generated system s in group g, cut from its selected render. G: the group's entry of the design;
    renders: {"<system>/<A>-<B>": render record}; D: common length of the group (s)."""
    k = renders[f"{s}/{G['A']}-{G['B']}"]
    y = read_audio(k["file"])
    zd, zf = k["zone_in_render_s"]
    a, n = int(round((zd - BEFORE_S) * SR)), int(round(D * SR))
    assert a >= 0 and a + n <= len(y), (g, s, a, n, len(y))
    return dict(
        audio=y[a : a + n],
        zone=(BEFORE_S, BEFORE_S + zf - zd),
        arrival=BEFORE_S + zf - zd,
        info={},
        rules={"place_v2": True, "system_gates_passed": k.get("passed")},
        seed=k.get("seed"),
        choice_rule=k.get("choice_rule"),
        detail=k.get("detail", {}),
    )


def stage_v2(a):
    groups, families = load_design(a.design)
    renders = json.load(open(a.renders))
    replay = json.load(open(a.replay_key)) if a.replay_key else None
    out = Path(a.out)
    excerpts, geometry = [], {}
    # 1. Every excerpt of every group, at the group's common length.
    for g, G in groups.items():
        recipe = renders[f"{G['recipe']}/{G['A']}-{G['B']}"]
        L = recipe["zone_in_render_s"][1] - recipe["zone_in_render_s"][0]
        for s in G["systems"]:
            if s not in REFERENCES:
                z = renders[f"{s}/{G['A']}-{G['B']}"]["zone_in_render_s"]
                assert abs((z[1] - z[0]) - L) < 0.05, (g, s, z, L)
        D = round(BEFORE_S + L + AFTER_S, 3)
        A, B = songs_of(a.songs, g, groups)
        place = json.load(open(Path(a.pairs) / f"{G['A']}-{G['B']}" / "choice.json"))
        refs, tA, tB = v2_references(g, G, A, B, place, D)
        geometry[g] = dict(D=D, L=round(L, 3), exit_A_s=tA, arrival_B_s=tB)
        for s in G["systems"]:
            x = refs[s] if s in refs else v2_generated(g, G, s, renders, D)
            excerpts.append(dict(group=g, system=s, **x))
        A.release()
        B.release()
    # 2. Variety, before any loudness change (window: exit -> exit + L).
    variety, removed = {}, []
    for g in groups:
        audio = {x["system"]: x["audio"] for x in excerpts if x["group"] == g}
        variety[g], r = variety_rule(audio, groups, g, BEFORE_S, BEFORE_S + geometry[g]["L"])
        removed += [dict(v, group=g) for v in r]
        excerpts = [x for x in excerpts if x["group"] != g or x["system"] in audio]
    for r in removed:
        print("removed for variety:", r)
    # 3. One loudness for all, lowered if any peak would pass -1 dBFS.
    import pyloudnorm as pyln

    meter = pyln.Meter(SR)
    Y = [edges(x["audio"]) for x in excerpts]
    loud = [meter.integrated_loudness(y) for y in Y]
    peaks = [peak_db(y) for y in Y]
    target = max(
        min(TARGET_LUFS, min(l + (PEAK_DBFS - p) for l, p in zip(loud, peaks))), FLOOR_LUFS
    )
    # 4. Random draws: group numbers, names, the repeated excerpt (or the recorded ones with --replay-key).
    rng = np.random.default_rng(secrets.randbits(64))
    if replay:
        shown = {int(e["plan_group"]): int(e["group"]) for e in replay["excerpts"]}
    else:
        order = rng.permutation(len(groups)) + 1
        shown = {g: int(order[i]) for i, g in enumerate(groups)}
    names = Names(rng, avoided_names(a.avoid_names_from))
    repeated_index = int(rng.integers(len(excerpts)))
    if replay:
        rep = next(e for e in replay["excerpts"] if e["repeated"])
        repeated_index = next(
            i
            for i, x in enumerate(excerpts)
            if x["group"] == int(rep["plan_group"]) and x["system"] == rep["system"]
        )
    recorded = (
        {
            (int(e["plan_group"]), e["system"], bool(e["repeated"])): e["file"]
            for e in replay["excerpts"]
        }
        if replay
        else {}
    )
    # 5. Write the mp3s and the key.
    folder = out / "excerpts"
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    key, manifest, rows = [], [], []
    for i, (x, y, l) in enumerate(zip(excerpts, Y, loud)):
        gain = target - l
        z = (y * 10 ** (gain / 20)).astype(np.float32)
        assert np.abs(z).max() <= 10 ** (PEAK_DBFS / 20) + 1e-4
        copies = [False] + ([True] if i == repeated_index else [])
        files = [recorded.get((x["group"], x["system"], rep_), None) or names() for rep_ in copies]
        sf.write(out / "tmp_excerpt.wav", z, SR, subtype="FLOAT")
        for j, n in enumerate(files):
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-y",
                    "-i",
                    str(out / "tmp_excerpt.wav"),
                    "-map_metadata",
                    "-1",
                    *MP3,
                    str(folder / n),
                ],
                check=True,
            )
            yd = decode(folder / n)
            G = groups[x["group"]]
            unlock = round(x["arrival"] + UNLOCK_AFTER_S, 2)
            key.append(
                dict(
                    file=n,
                    group=shown[x["group"]],
                    plan_group=x["group"],
                    pair=f"{G['A']} → {G['B']}",
                    system=x["system"],
                    before_after=families[x["system"]][0],
                    system_name=families[x["system"]][1],
                    exit_A_s=geometry[x["group"]]["exit_A_s"],
                    arrival_B_s=geometry[x["group"]]["arrival_B_s"],
                    exit_in_excerpt_s=BEFORE_S,
                    zone_in_excerpt_s=[round(v, 3) for v in x["zone"]],
                    arrival_in_excerpt_s=round(x["arrival"], 3),
                    unlock_s=unlock,
                    duration_s=round(len(yd) / SR, 3),
                    seed=x["seed"],
                    choice_rule=x["choice_rule"],
                    rules=x["rules"],
                    info=x["info"],
                    detail=x["detail"],
                    loudness_lufs_mp3=round(meter.integrated_loudness(yd), 2),
                    peak_dbfs_mp3=round(20 * np.log10(np.abs(yd).max()), 2),
                    gain_db=round(gain, 2),
                    repeated=(j == 1),
                    repeated_of=(files[0] if j == 1 else None),
                )
            )
            manifest.append(
                dict(
                    file=n,
                    group=shown[x["group"]],
                    duration_s=round(len(yd) / SR, 2),
                    unlock_s=unlock,
                )
            )
            rows.append(
                clip_row(
                    f"g{shown[x['group']]}", n, folder, x["zone"], len(yd) / SR, G, x["system"]
                )
            )
        (out / "tmp_excerpt.wav").unlink()
    meta = dict(
        series="study_v2",
        version=2,
        n_files=len(manifest),
        groups=len(groups),
        loudness_target_lufs=round(target, 2),
        format="mp3 256 kb/s, 44.1 kHz, stereo",
        instructions="The versions of one group link the same pair of songs; present them together, order drawn per listener. "
        "unlock_s: time in the excerpt from which the grade can be given.",
    )
    write_outputs(
        out,
        meta,
        manifest,
        key,
        rows,
        extra_key=dict(
            groups={str(shown[g]): f"{G['A']}-{G['B']}" for g, G in groups.items()},
            geometry={str(shown[g]): v for g, v in geometry.items()},
            variety={str(shown[g]): v for g, v in variety.items()},
            removed_for_variety=[
                dict(r, group=shown[r["group"]], plan_group=r["group"]) for r in removed
            ],
        ),
        controls=controls_v2(key, variety, removed, shown),
    )


def controls_v2(key, variety, removed, shown):
    # Checks that say nothing about which file is which system.
    dur = {}
    for c in key:
        dur.setdefault(c["group"], []).append(c["duration_s"])
    loud = [c["loudness_lufs_mp3"] for c in key]
    above = sum(v["r"] >= VARIETY_THRESHOLD for g in variety for v in variety[g])
    return dict(
        n_files=len(key),
        durations_per_group={str(g): [min(v), max(v)] for g, v in sorted(dur.items())},
        durations_equal_within_3_s=all(max(v) - min(v) <= 3.0 for v in dur.values()),
        exit_of_A_at_s=BEFORE_S,
        loudness_lufs=[min(loud), max(loud)],
        peak_dbfs_max=max(c["peak_dbfs_mp3"] for c in key),
        unlock_inside_excerpt=all(0 < c["unlock_s"] < c["duration_s"] for c in key),
        variety_max_per_group={str(shown[g]): max(v["r"] for v in variety[g]) for g in variety},
        variety_threshold=VARIETY_THRESHOLD,
        variety_above_threshold=above,
        removed_for_variety=len(removed),
    )


# ---- v3
def style_change_in_excerpt(style_change, g):
    """time (s, in the excerpt) where the full-system interlude changes style: the render time minus (14 - 5) s."""
    return round(float(style_change[str(g)]) - (RENDER_CONTEXT_S - BEFORE_S), 3)


def v3_extra_b(entries, G, renders, D):
    """Seconds of real B that can be added (4 at most): limited by the shortest generated render of the group.
    entries: the group's rows of the v2 key; G: the group's entry of the design; renders: as in v2_generated; D: v2 length (s)."""
    room = []
    for e in entries:
        if e["repeated"] or e["system"] in REFERENCES:
            continue
        k = renders[f"{e['system']}/{G['A']}-{G['B']}"]
        room.append(len(read_audio(k["file"])) / SR - (k["zone_in_render_s"][0] - BEFORE_S) - D)
    return (
        min(V3_EXTRA_B_S, float(np.floor((min(room) - 0.005) * 100) / 100))
        if room
        else V3_EXTRA_B_S
    )


def v3_reference(s, A, B, tA, tB, D, centre, target, meter, recorded_start=None):
    """C, X or X+ with its transition centred on `centre` (the cut falls at it); same loudness target as v2, peak <= -1 dBFS.
    recorded_start (replay only): the key keeps the centre rounded to 3 decimals, which can move a start that sits on a
    rounding boundary by 0.01 s; the replay therefore takes the start written in the key."""
    f = RT.TRANSITIONS[s]
    _, info0 = f(A, B, tA, tB, before=BEFORE_S, after=REF_BUILD_AFTER_S)
    T = info0["zone_end_s"] - info0["zone_start_s"]
    start = (
        round(max(V3_MIN_START_S, centre - T / 2), 2) if recorded_start is None else recorded_start
    )
    after = float(np.ceil((D - start - T + 0.05) * 100) / 100)
    y, info = f(A, B, tA, tB, before=start, after=after)
    y = y[: int(round(D * SR))]
    assert abs(len(y) / SR - D) < 0.03, (s, len(y) / SR, D)
    y = edges(y)
    gain = target - meter.integrated_loudness(y)
    if peak_db(y) + gain > PEAK_DBFS:
        gain = PEAK_DBFS - peak_db(y)
    return (y * 10 ** (gain / 20)).astype(np.float32), dict(
        start=start,
        T=round(T, 3),
        centre=round(centre, 3),
        gain_db=round(gain, 2),
        arrival=round(start + T, 3),
        info=info,
    )


def v3_generated(e, G, renders, D):
    """the same render, same start (exit - 5 s) and same gain as v2, now D long (peak kept <= -1 dBFS)."""
    k = renders[f"{e['system']}/{G['A']}-{G['B']}"]
    y = read_audio(k["file"])
    a, n = int(round((k["zone_in_render_s"][0] - BEFORE_S) * SR)), int(round(D * SR))
    assert a >= 0 and a + n <= len(y), (e["system"], a + n, len(y))
    z = edges(y[a : a + n])
    gain = e["gain_db"]
    if peak_db(z) + gain > PEAK_DBFS:
        gain = PEAK_DBFS - peak_db(z)
    return (z * 10 ** (gain / 20)).astype(np.float32), dict(
        start=BEFORE_S,
        arrival=e["arrival_in_excerpt_s"],
        gain_db=round(gain, 2),
        gain_v2=e["gain_db"],
    )


def stage_v3(a):
    import pyloudnorm as pyln

    groups, _ = load_design(a.design)
    renders = json.load(open(a.renders))
    K2 = json.load(open(a.v2_key))
    style_change = json.load(open(a.style_change))
    replay = json.load(open(a.replay_key)) if a.replay_key else None
    target = float(K2["loudness_target_lufs"])
    rng = np.random.default_rng(secrets.randbits(64))
    meter = pyln.Meter(SR)
    out = Path(a.out)
    folder = out / "excerpts"
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    names = Names(rng, [e["file"] for e in K2["excerpts"]] + avoided_names(a.avoid_names_from))
    recorded_centre = (
        {
            (int(e["plan_group"]), e["system"]): e["v3"]["centre"]
            for e in replay["excerpts"]
            if "centre" in e.get("v3", {})
        }
        if replay
        else {}
    )
    recorded_start = (
        {
            (int(e["plan_group"]), e["system"]): e["exit_in_excerpt_s"]
            for e in replay["excerpts"]
            if "centre" in e.get("v3", {})
        }
        if replay
        else {}
    )
    recorded_name = (
        {
            (int(e["plan_group"]), e["system"], bool(e["repeated"])): e["file"]
            for e in replay["excerpts"]
        }
        if replay
        else {}
    )
    by_group = {}
    for e in K2["excerpts"]:
        by_group.setdefault(int(e["plan_group"]), []).append(e)
    key, manifest, rows, variety, removed, made, extra_b = [], [], [], {}, [], {}, {}
    for g, entries in sorted(by_group.items()):
        G = groups[g]
        A, B = songs_of(a.songs, g, groups)
        tA, tB, D = entries[0]["exit_A_s"], entries[0]["arrival_B_s"], entries[0]["duration_s"]
        L = K2["geometry"][str(entries[0]["group"])]["L"]
        extra_b[g] = v3_extra_b(entries, G, renders, D)
        D = round(D + extra_b[g], 3)
        ts = style_change_in_excerpt(style_change, g)
        audio = {}
        # 1. Rebuild every non-repeated excerpt of the group.
        for e in entries:
            if e["repeated"]:
                continue
            s = e["system"]
            if s in REFERENCES:
                centre = recorded_centre.get(
                    (g, s), ts + float(rng.uniform(-V3_JITTER_S, V3_JITTER_S))
                )
                audio[s], made[s, g] = v3_reference(
                    s, A, B, tA, tB, D, centre, target, meter, recorded_start.get((g, s))
                )
                made[s, g]["style_change_s"] = ts
            else:
                audio[s], made[s, g] = v3_generated(e, G, renders, D)
        A.release()
        B.release()
        # 2. Variety, same window as in v2.
        variety[g], r = variety_rule(audio, groups, g, BEFORE_S, BEFORE_S + L)
        removed += [dict(v, plan_group=g) for v in r]
        for v in r:
            print("removed for variety:", v)
        # 3. Write: new names for everything; the repeated excerpt keeps its system and gets its own name.
        for e in entries:
            s = e["system"]
            if s not in audio:
                continue
            if (s, g, "name") not in made:
                made[s, g, "name"] = recorded_name.get((g, s, False)) or names()
            n = (
                (recorded_name.get((g, s, True)) or names())
                if e["repeated"]
                else made[s, g, "name"]
            )
            write_mp3(audio[s], folder / n, out / "tmp_v3.wav")
            m = made[s, g]
            yd = decode(folder / n)
            zone = [m["start"], m["arrival"]] if s in REFERENCES else e["zone_in_excerpt_s"]
            c = dict(
                e,
                file=n,
                version=3,
                zone_in_excerpt_s=zone,
                arrival_in_excerpt_s=m["arrival"],
                exit_in_excerpt_s=m["start"],
                unlock_s=round(m["arrival"] + UNLOCK_AFTER_S, 2),
                duration_s=round(len(yd) / SR, 3),
                loudness_lufs_mp3=round(meter.integrated_loudness(yd), 2),
                peak_dbfs_mp3=round(20 * np.log10(np.abs(yd).max()), 2),
                gain_db=m["gain_db"],
                v3=(
                    {k: m[k] for k in ("centre", "style_change_s")}
                    if s in REFERENCES
                    else dict(gain_v2=m["gain_v2"], b_added_s=extra_b[g])
                ),
                repeated_of=(made[s, g, "name"] if e["repeated"] else None),
                file_v2=e["file"],
            )
            key.append(c)
            manifest.append(
                dict(
                    file=n,
                    group=c["group"],
                    duration_s=round(c["duration_s"], 2),
                    unlock_s=c["unlock_s"],
                )
            )
            rows.append(clip_row(f"g{c['group']}", n, folder, zone, len(yd) / SR, G, s))
    meta = dict(
        series="study_v3",
        version=3,
        n_files=len(manifest),
        groups=len(by_group),
        loudness_target_lufs=target,
        format="mp3 256 kb/s, 44.1 kHz, stereo",
        instructions="Version 3: generated excerpts identical to version 2; cut and fades placed near the style change of the group's interlude.",
    )
    write_outputs(
        out,
        meta,
        manifest,
        key,
        rows,
        extra_key=dict(
            groups=K2["groups"],
            geometry=K2["geometry"],
            variety={str(g): v for g, v in variety.items()},
            removed_for_variety_v2=K2.get("removed_for_variety"),
            removed_for_variety_v3=removed,
        ),
        controls=controls_v3(key, made, variety, removed),
    )


def controls_v3(key, made, variety, removed):
    dur = {}
    for c in key:
        dur.setdefault(c["group"], []).append(c["duration_s"])
    return dict(
        n_files=len(key),
        durations_per_group={str(g): [min(v), max(v)] for g, v in sorted(dur.items())},
        durations_equal_within_3_s=all(max(v) - min(v) <= 3 for v in dur.values()),
        loudness_lufs=[
            min(c["loudness_lufs_mp3"] for c in key),
            max(c["loudness_lufs_mp3"] for c in key),
        ],
        peak_dbfs_max=max(c["peak_dbfs_mp3"] for c in key),
        gains_changed_by_peak=sum(
            1
            for v in made.values()
            if isinstance(v, dict) and "gain_v2" in v and abs(v["gain_db"] - v["gain_v2"]) > 0.01
        ),
        variety_max_per_group={str(g): max(v["r"] for v in variety[g]) for g in variety},
        variety_above_threshold=sum(
            v["r"] >= VARIETY_THRESHOLD for g in variety for v in variety[g]
        ),
        removed_for_variety_v3=len(removed),
        reference_transitions={
            f"{s}/g{g}": dict(start=v["start"], end=v["arrival"], style_change=v["style_change_s"])
            for (s, g, *rest), v in made.items()
            if not rest and s in REFERENCES
        },
    )


# ---- outputs
def clip_row(page, name, folder, zone, duration, G, system):
    """one row of the clip table read by 13_metrics (grades are 0 until the study is analysed)."""
    return dict(
        clip_id=f"study/{page}/{name.replace('.mp3', '')}",
        file=str(folder / name),
        zone_start_s=zone[0],
        zone_end_s=zone[1],
        duration_s=round(duration, 4),
        pair=f"{G['A']}-{G['B']}",
        family=system,
        zone_generated=int(system not in REFERENCES),
        blind_system="",
        author_mean="0",
        mean_grade="0",
    )


def write_outputs(out, meta, manifest, key, rows, extra_key, controls):
    manifest.sort(key=lambda m: (m["group"], m["file"]))
    json.dump(
        dict(meta, excerpts=manifest),
        open(out / "manifest.json", "w"),
        indent=1,
        ensure_ascii=False,
        default=float,
    )
    json.dump(
        dict(
            meta,
            warning="KEY: do not open before grading; never share while the study is online.",
            **extra_key,
            excerpts=key,
        ),
        open(out / "key.json", "w"),
        indent=1,
        ensure_ascii=False,
        default=float,
    )
    with open(out / "excerpts.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    json.dump(
        controls, open(out / "controls.json", "w"), indent=1, ensure_ascii=False, default=float
    )
    print(json.dumps(controls, ensure_ascii=False, default=float))


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="stage", required=True)
    for name in ("v2", "v3"):
        q = sub.add_parser(name)
        q.add_argument(
            "--design", required=True, help="study_design.json (groups, systems, families)"
        )
        q.add_argument("--songs", required=True, help="folder of song folders (see song.py)")
        q.add_argument(
            "--renders", required=True, help="selected render per system and pair (see README)"
        )
        q.add_argument("--out", required=True)
        q.add_argument("--replay-key", default=None, help="reuse the random draws of this key")
        q.add_argument(
            "--avoid-names-from",
            nargs="*",
            default=None,
            help="folders of earlier excerpts whose names must not be reused",
        )
    sub.choices["v2"].add_argument(
        "--pairs",
        required=True,
        help="folder of pair folders with choice.json (exit_s, arrival_s), from 10_choosing",
    )
    sub.choices["v3"].add_argument("--v2-key", required=True)
    sub.choices["v3"].add_argument(
        "--style-change",
        required=True,
        help="JSON {plan group: time in the full-system render where B's material enters}",
    )
    a = p.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    stage_v2(a) if a.stage == "v2" else stage_v3(a)


if __name__ == "__main__":
    main()
