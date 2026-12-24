"""A listening page of 30 generated zones chosen by the measures and not by ear, with the predictions written first.

The rule:
  - pool: every candidate render nobody has listened to, minus the duplicates flagged by its own chain;
  - "passes" = the render passes the gates of its own chain; "high PQ" = Audiobox PQ of the zone >= median of the pool;
  - 10 "good" (passes AND high PQ), 10 "bad" (refused AND low PQ), 10 "between" (5 pass with a low PQ, 5 refused with a high PQ);
  - inside a cell the systems take turns; inside a system, the pair least present on the page first, then the most extreme PQ;
  - two clips of the same pair must not correlate at 0.94 or more on the zone: the second is replaced by the next one.
A clip is the zone with 3 s on each side. 5 clips are repeated without notice, at least 8 clips after their first hearing.
Order: trios (one good, one bad, one between), so that stopping early leaves a balanced sample. Equal loudness, neutral
random file names, no tag in the mp3. The key and the predictions are written to separate files.

Candidates table (CSV): clip_id, file, zone_start_s, zone_end_s, pair, system, passes (1/0), duplicate (1/0), pq,
refused_voice (1/0), refused_dip (1/0).

    python zone_page.py plan  --candidates <CSV>                       prints the 30 chosen clips and their cell (JSON)
    python zone_page.py build --candidates <CSV> --out <page folder> --key <key.json> --predictions <predictions.json>
"""

import argparse
import csv
import json
import random
import secrets
import subprocess
import sys
import tempfile
from collections import Counter
from itertools import cycle
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

# ---- settings
SR = 44100
EDGE_S = 3.0  # 3 s of the songs on each side of the zone
FADE_IN_S, FADE_OUT_S = 0.02, 0.30
# as in the listening study: -16 LUFS, lowered for all if a peak would pass -1 dBFS
TARGET_LUFS, PEAK_DBFS = (-16.0, -1.0)
PER_CELL = dict(good=10, bad=10, between_pass=5, between_refused=5)
# the cells where candidates are rare are served first
CELL_ORDER = ("good", "between_pass", "bad", "between_refused")
SYSTEM_ORDER = dict(
    good=["F1", "F6", "P", "G"],
    between_pass=["F1", "F6", "P", "G"],
    bad=["G", "P", "F6", "F1"],
    between_refused=["G", "P", "F1", "F6"],
)
REPEATS = dict(good=2, bad=2, between=1)
REPEAT_MIN_GAP, REPEAT_FIRST_POSITION = 8, 12
NAME_ALPHABET = "abcdefghjkmnpqrstuvwxyz23456789"
PAGE_NAME, STORAGE_KEY = "zone_page", "zone_page_v1"
MP3_BITRATE = "256k"


# ---- the choice
def read_candidates(table):
    table = Path(table)
    rows = []
    for r in csv.DictReader(open(table, encoding="utf-8")):
        audio = Path(r["file"])
        rows.append(
            dict(
                id=r["clip_id"],
                file=str(audio if audio.is_absolute() else table.parent / audio),
                system=r["system"],
                pair=r["pair"],
                zone_start=float(r["zone_start_s"]),
                zone_end=float(r["zone_end_s"]),
                passes=r["passes"] == "1",
                duplicate=r["duplicate"] == "1",
                pq=float(r["pq"]),
                refused_voice=r["refused_voice"] == "1",
                refused_dip=r["refused_dip"] == "1",
            )
        )
    return rows


def cells(pool):
    """The four cells (gates x PQ against the pool median), each sorted from the most extreme PQ."""
    median = float(np.median([r["pq"] for r in pool]))
    cell = dict(good=[], bad=[], between_pass=[], between_refused=[])
    for r in pool:
        if r["duplicate"]:
            continue
        high = r["pq"] >= median
        cell[
            (
                "good"
                if r["passes"] and high
                else "between_pass" if r["passes"] else "between_refused" if high else "bad"
            )
        ].append(r)
    for name, rows in cell.items():
        rows.sort(key=lambda r: -r["pq"] if name in ("good", "between_refused") else r["pq"])
    return cell, median


class Resemblance:
    """Two clips of the same pair whose zones correlate at 0.94 or more are heard as the same clip (rule of 11_selection)."""

    def __init__(self):
        sys.path.insert(0, str(HERE.parents[1] / "11_selection"))
        import gates
        import soundfile as sf

        self.gates, self.sf, self.mels = gates, sf, {}

    def mel(self, r):
        if r["id"] not in self.mels:
            y, _ = self.sf.read(r["file"], dtype="float32", always_2d=True)
            self.mels[r["id"]] = self.gates.log_mel(y, r["zone_start"], r["zone_end"])
        return self.mels[r["id"]]

    def too_close(self, r, taken):
        return any(
            t["pair"] == r["pair"]
            and self.gates.mel_corr(self.mel(r), self.mel(t)) >= self.gates.DUPLICATE_CORR
            for t in taken
        )


def choose(pool, too_close):
    cell, median = cells(pool)
    taken, removed = [], []
    for name in CELL_ORDER:
        n = empty_turns = 0
        for system in cycle(SYSTEM_ORDER[name]):
            if n >= PER_CELL[name] or empty_turns >= len(SYSTEM_ORDER[name]):
                break
            used = Counter(t["pair"] for t in taken)
            free = [
                r
                for r in cell[name]
                if r["system"] == system and r not in taken and r["id"] not in removed
            ]
            free.sort(key=lambda r: (used[r["pair"]], cell[name].index(r)))
            pick = None
            for candidate in free:
                if too_close(candidate, taken):
                    removed.append(candidate["id"])
                    continue
                pick = candidate
                break
            if pick is None:
                empty_turns += 1
                continue
            empty_turns = 0
            pick["cell"] = name
            pick["class"] = "between" if name.startswith("between") else name
            taken.append(pick)
            n += 1
    return taken, median, removed


def prediction(r, median):
    """What the measures announce for one clip."""
    announced = [
        d
        for d, flag in (("invented_voice", r["refused_voice"]), ("empty_or_hole", r["refused_dip"]))
        if flag
    ]
    if r["class"] == "good":
        wrong = "no"
    elif r["class"] == "bad":
        wrong = "yes"
    else:
        wrong = f"the two readings disagree: the gates say {'no' if r['passes'] else 'yes'}, Audiobox PQ says {'no' if r['pq'] >= median else 'yes'}"
    quality = dict(good="high (4 or 5)", bad="low (1 or 2)", between="medium (3)")[r["class"]]
    return dict(
        announced_class=r["class"],
        cell=r["cell"],
        gates_pass=r["passes"],
        ab_PQ_Z=round(r["pq"], 3),
        high_pq=bool(r["pq"] >= median),
        wrong_or_broken_announced=wrong,
        defects_announced_by_the_gates=announced,
        quality_announced=quality,
    )


# ---- the order and the sound
def play_order(taken, rng):
    """Balanced trios, then the repeats slipped in at least 8 positions after the first hearing, never two in a row."""
    by_class = {k: [r for r in taken if r["class"] == k] for k in ("good", "bad", "between")}
    for rows in by_class.values():
        rng.shuffle(rows)
    base = []
    for t in range(min(len(v) for v in by_class.values())):
        trio = [by_class[k][t] for k in by_class]
        rng.shuffle(trio)
        base += trio
    for _ in range(10000):
        # the repeated clips are drawn again at each try: a clip first heard in the last trios can never be repeated 8 positions later
        repeats = [r for k, n in REPEATS.items() for r in rng.sample(by_class[k], n)]
        places = sorted(
            rng.sample(range(REPEAT_FIRST_POSITION, len(base) + len(repeats)), len(repeats))
        )
        rng.shuffle(repeats)
        if any(b - a < 2 for a, b in zip(places, places[1:])):
            continue
        sequence = list(base)
        for place, r in sorted(zip(places, repeats), key=lambda z: z[0]):
            sequence.insert(place, dict(r, repeated=True))
        first = lambda r: next(
            j for j, x in enumerate(sequence) if x["id"] == r["id"] and not x.get("repeated")
        )  # noqa
        if all(i - first(r) >= REPEAT_MIN_GAP for i, r in enumerate(sequence) if r.get("repeated")):
            return sequence
    raise RuntimeError("no valid order found")


def clip_sound(r):
    """The zone with 3 s on each side, edges softened."""
    import soundfile as sf

    y, sr = sf.read(r["file"], dtype="float32", always_2d=True)
    assert sr == SR, (r["id"], sr)
    y = y[
        int(round((r["zone_start"] - EDGE_S) * SR)) : int(round((r["zone_end"] + EDGE_S) * SR))
    ].copy()
    n_in, n_out = int(FADE_IN_S * SR), int(FADE_OUT_S * SR)
    y[:n_in] *= np.linspace(0, 1, n_in)[:, None]
    y[-n_out:] *= np.linspace(1, 0, n_out)[:, None]
    return y


def write_mp3(y, path):
    import soundfile as sf

    with tempfile.TemporaryDirectory() as tmp:
        sf.write(f"{tmp}/a.wav", y, SR, subtype="PCM_24")
        # no metadata and bit-exact flags: nothing in the file tells where it comes from
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-i",
                f"{tmp}/a.wav",
                "-map_metadata",
                "-1",
                "-fflags",
                "+bitexact",
                "-c:a",
                "libmp3lame",
                "-b:a",
                MP3_BITRATE,
                "-ar",
                str(SR),
                str(path),
            ],
            check=True,
        )


def neutral_name(rng, used):
    while True:
        name = "clip_" + "".join(rng.choice(NAME_ALPHABET) for _ in range(5))
        if name not in used:
            used.add(name)
            return name


def build(a):
    import pyloudnorm

    pool = read_candidates(a.candidates)
    taken, median, removed = choose(pool, Resemblance().too_close)
    rng = random.Random(secrets.randbits(64))  # order and names must not be guessable from the code
    sequence = play_order(taken, rng)
    meter = pyloudnorm.Meter(SR)
    sounds = {r["id"]: clip_sound(r) for r in taken}
    loudness = {i: meter.integrated_loudness(y) for i, y in sounds.items()}
    # one loudness for all, lowered until no clip peaks above -1 dBFS
    target = min(
        [TARGET_LUFS]
        + [
            PEAK_DBFS - (20 * np.log10(np.abs(y).max() + 1e-12) - loudness[i])
            for i, y in sounds.items()
        ]
    )
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    names, clips, key, predictions = set(), [], [], {}
    for position, r in enumerate(sequence, 1):
        name = neutral_name(rng, names)
        gain = target - loudness[r["id"]]
        y = (sounds[r["id"]] * 10 ** (gain / 20)).astype(np.float32)
        write_mp3(y, out / f"{name}.mp3")
        duration = round(len(y) / SR, 2)
        clips.append(
            dict(id=name, f=f"{name}.mp3", d=duration, z=[EDGE_S, round(duration - EDGE_S, 2)])
        )
        key.append(
            dict(
                position=position,
                id=name,
                repeated=bool(r.get("repeated")),
                clip_id=r["id"],
                system=r["system"],
                pair=r["pair"],
                **{"class": r["class"]},
                cell=r["cell"],
                gates_pass=r["passes"],
                ab_PQ_Z=r["pq"],
                gain_db=round(float(gain), 2),
            )
        )
        predictions[name] = prediction(r, median)
    page = (HERE / "zone_page.html").read_text(encoding="utf-8")
    minutes = round(sum(c["d"] for c in clips) / 60)
    for mark, value in (
        ("__CLIPS__", json.dumps(clips)),
        ("__CLE__", STORAGE_KEY),
        ("__NOM__", PAGE_NAME),
        ("__N__", str(len(clips))),
        ("__MIN__", str(minutes)),
    ):
        page = page.replace(mark, value)
    (out / "index.html").write_text(page, encoding="utf-8")
    json.dump(
        dict(page=PAGE_NAME, target_lufs=round(float(target), 2), pool_median_pq=median, clips=key),
        open(a.key, "w"),
        indent=1,
    )
    json.dump(
        dict(
            written="before any listening",
            pool_median_pq=round(median, 3),
            removed_for_resemblance=len(removed),
            per_clip=predictions,
        ),
        open(a.predictions, "w"),
        indent=1,
    )
    print(
        len(clips),
        "files,",
        len(taken),
        "different clips,",
        minutes,
        "min; key and predictions written",
    )


def plan(a):
    taken, median, removed = choose(read_candidates(a.candidates), Resemblance().too_close)
    print(
        json.dumps(
            dict(
                pool_median_pq=median,
                removed_for_resemblance=removed,
                chosen=[
                    dict(clip_id=r["id"], cell=r["cell"], system=r["system"], pair=r["pair"])
                    for r in taken
                ],
            ),
            indent=1,
        )
    )


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("command", choices=["plan", "build"])
    p.add_argument("--candidates", required=True)
    p.add_argument(
        "--out", help="build: folder for index.html and the mp3 files (audio: not shipped)"
    )
    p.add_argument("--key", help="build: where to write the key (keep it away from the listener)")
    p.add_argument("--predictions", help="build: where to write the predictions")
    a = p.parse_args()
    {"plan": plan, "build": build}[a.command](a)


if __name__ == "__main__":
    main()
