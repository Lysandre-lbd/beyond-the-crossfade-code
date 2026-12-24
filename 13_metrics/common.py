"""Shared by every measure script: the table of graded clips, the windows, audio decoding, the wait on free memory,
and the results file (one JSON per family of measures, resumable clip by clip). Needs numpy only.
"""

import csv
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

# ---- settings
WINDOWS = ("E", "Z", "W8")  # E = whole clip, Z = transition zone, W8 = 8 s around the arrival in B
HALF_W8 = 4.0  # W8 = [zone end - 4 s, zone end + 4 s]
MEMORY_LEVEL_DEFAULT = 45  # wait while macOS kern.memorystatus_level < 45
MEMORY_POLL_S = 15  # seconds between two memory checks

# French column names of our first result files, still read (column -> French name).
COLUMN_ALIASES = {
    "file": "fichier",
    "zone_start_s": "zone_debut_s",
    "zone_end_s": "zone_fin_s",
    "duration_s": "duree_s",
    "pair": "paire",
    "family": "famille",
    "zone_generated": "zone_generee",
    # name of this column in our first tables
    "blind_system": "systeme_E93",
    "author_mean": "moyenne_auteur",
    "mean_grade": "moyenne",
    "author_grades": "notes_auteur",
    "second_listener_grades": "notes_second_auditeur",
}

# French measure keys of the same files: loading renames them (prefix match, first hit wins).
KEY_RENAMES = [
    ("rugosite_", "roughness_"),
    ("harmonicite_", "harmonicity_"),
    ("phase_arrivee", "phase_at_arrival"),
    ("pente_timbre_", "timbre_slope_"),
    ("saut_niveau_", "level_jump_"),
    ("creux_", "dip_"),
    ("quintes_", "fifths_"),
    ("J_entree", "J_entry"),
    ("J_arrivee", "J_arrival"),
    ("J_dedans_min", "J_inside_min"),
    ("J_dedans_moy", "J_inside_mean"),
    ("J_moy_", "J_mean_"),
    ("cocola_avant_", "cocola_before_"),
    ("cocola_apres_", "cocola_after_"),
    ("cocola_batt_", "cocola_drums_"),
    ("cocola_voix_", "cocola_vocals_"),
    ("se_musicalite_", "se_musicality_"),
    ("se_memorabilite_", "se_memorability_"),
    ("se_clarte_", "se_clarity_"),
    ("se_naturel_", "se_naturalness_"),
]


def clean_key(key):
    for old, new in KEY_RENAMES:
        if key.startswith(old):
            return new + key[len(old) :]
    return key


def log(*parts, journal=None):
    line = time.strftime("%d/%m %H:%M:%S ") + " ".join(str(p) for p in parts)
    print(line, flush=True)
    if journal:
        Path(journal).parent.mkdir(parents=True, exist_ok=True)
        with open(journal, "a") as f:
            f.write(line + "\n")


def memory_level():
    """macOS free-memory level in percent (100 elsewhere, so the wait never blocks on other systems)."""
    try:
        out = subprocess.run(
            ["sysctl", "-n", "kern.memorystatus_level"], capture_output=True, text=True
        ).stdout
        return int(out.strip())
    except Exception:
        return 100


def wait_for_memory(level=MEMORY_LEVEL_DEFAULT):
    # Other jobs share the machine: never load a model or a clip while free memory is low.
    n = 0
    while memory_level() < level:
        if n % 8 == 0:
            log(f"waiting for memory: level {memory_level()} < {level}")
        time.sleep(MEMORY_POLL_S)
        n += 1


def _get(row, name):
    """Value of a column, under its name or its French name (COLUMN_ALIASES)."""
    if name in row:
        return row[name]
    return row.get(COLUMN_ALIASES.get(name, name), "")


def clip_id(row):
    # Some tables build the id as "series/page/clip"; otherwise the table gives clip_id directly.
    if row.get("clip_id"):
        return row["clip_id"]
    return f"{row['serie']}/{row['page']}/{row['extrait']}"


def grade(row):
    """Grade a measure is compared with: the first listener's mean grade, or the mean of both listeners for the pilot
    blind-test clips. None for a clip nobody graded (the candidates of 15_census are only measured).
    """
    blind = _get(row, "blind_system")
    value = (
        _get(row, "mean_grade") if blind else (_get(row, "author_mean") or _get(row, "mean_grade"))
    )
    return float(value) if value not in ("", None) else None


def read_clips(table):
    """The graded clips, in table order: id, audio file, zone, pair, pilot blind-test system and grade."""
    table = Path(table)
    clips = []
    for row in csv.DictReader(open(table, encoding="utf-8")):
        audio = Path(_get(row, "file"))
        if not audio.is_absolute():
            audio = table.parent / audio
        duration = _get(row, "duration_s")
        clips.append(
            dict(
                id=clip_id(row),
                file=str(audio),
                zone_start=float(_get(row, "zone_start_s")),
                zone_end=float(_get(row, "zone_end_s")),
                duration=float(duration) if duration else None,
                pair=_get(row, "pair"),
                family=_get(row, "family"),
                zone_generated=int(_get(row, "zone_generated") or 0),
                blind_system=_get(row, "blind_system") or None,
                grade=grade(row),
            )
        )
    return clips


def read_rows(table):
    return list(csv.DictReader(open(table, encoding="utf-8")))


def decode(path, sr=44100, mono=True):
    """Audio decoded by ffmpeg as float32: shape (n,) when mono, (n, 2) otherwise."""
    channels = 1 if mono else 2
    out = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(path),
            "-f",
            "f32le",
            "-ac",
            str(channels),
            "-ar",
            str(sr),
            "-",
        ],
        capture_output=True,
        check=True,
    ).stdout
    x = np.frombuffer(out, dtype=np.float32).copy()
    return x if mono else x.reshape(-1, 2)


def windows(clip, duration, with_entry=False):
    """(start, end) in seconds of each window, clipped to the clip. WA = 8 s around the zone start (consonance only)."""
    zs, ze = clip["zone_start"], clip["zone_end"]
    w = dict(
        E=(0.0, duration),
        Z=(zs, min(ze, duration)),
        W8=(max(0.0, ze - HALF_W8), min(duration, ze + HALF_W8)),
    )
    if with_entry:
        w["WA"] = (max(0.0, zs - HALF_W8), min(duration, zs + HALF_W8))
    return w


def cut(x, sr, t0, t1):
    return x[int(round(t0 * sr)) : int(round(t1 * sr))]


class ResultsFile:
    """One JSON per family: {"meta": {...}, "values": {clip_id: {measure: value}}}; saved after each clip so a stopped run resumes."""

    def __init__(self, folder, family, meta=None):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self.path = folder / f"{family}.json"
        self.data = (
            json.load(open(self.path)) if self.path.exists() else dict(meta=meta or {}, values={})
        )
        if meta:
            self.data["meta"].update(meta)

    def done(self, cid):
        return cid in self.data["values"]

    def put(self, cid, values):
        clean = {
            k: (None if (isinstance(x, float) and not np.isfinite(x)) else x)
            for k, x in values.items()
        }
        self.data["values"][cid] = clean
        tmp = self.path.with_suffix(".tmp")
        json.dump(self.data, open(tmp, "w"), ensure_ascii=False, indent=0)
        os.replace(tmp, self.path)


def load_measures(folder):
    """All measure files of a folder → ({clip_id: {key: value}}, {key: family}).
    Files with the French keys (KEY_RENAMES) are read too."""
    values, source = {}, {}
    for f in sorted(Path(folder).glob("*.json")):
        d = json.load(open(f))
        for cid, v in (d.get("values") or d.get("valeurs") or {}).items():
            for k, x in v.items():
                k = clean_key(k)
                values.setdefault(cid, {})[k] = x
                source[k] = f.stem
    return values, source


def common_args(parser):
    """Arguments every measure script takes."""
    parser.add_argument(
        "--clips", required=True, help="CSV of graded clips (see README, 'Clip table')"
    )
    parser.add_argument(
        "--out", required=True, help="folder for the measure files (one JSON per family)"
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="measure at most this many new clips (for a quick check)",
    )
    parser.add_argument("--only", nargs="*", default=None, help="measure only these clip ids")
    parser.add_argument("--journal", default=None, help="optional log file")
    return parser


def selected(clips, args):
    if args.only:
        keep = set(args.only)
        clips = [c for c in clips if c["id"] in keep]
    return clips
