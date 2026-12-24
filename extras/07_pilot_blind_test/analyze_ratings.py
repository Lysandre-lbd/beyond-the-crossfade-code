"""The tables of the pilot blind test: grades per system and per pair (the repeats are left out of the means), Spearman
between the two listeners, gap between a repeat and its first hearing and, with --judge, the judge's measures per system.

    python analyze_ratings.py --ratings L01.csv L02.csv --key key.json [--judge judge_on_clips.json] --out <dir>
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

# ---- settings
SYSTEMS = [
    ("X", "crossfade"),
    ("G", "pretrained model alone"),
    ("P", "pair model alone"),
    ("S", "full system"),
]
PAIRS = [
    ("song05-song08", "Song 05 → Song 08"),
    ("song03-song02", "Song 03 → Song 02"),
    ("song17-song20", "Song 17 → Song 20"),
]
# sort sign: −1 = higher is better
JUDGE_MEASURES = (("J_entree", -1), ("J_arrivee", -1), ("J_dedans_min", -1), ("timbre_max", 1))


def read_ratings(path):
    """clip -> (grade or None, marks in s)."""
    return {
        r["clip"]: (
            int(r["rating"]) if r["rating"] else None,
            [float(x) for x in r["marks_s"].split(";") if x],
        )
        for r in csv.DictReader(open(path))
    }


def fmt(x):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.2f}"


def mean_or_none(v):
    return float(np.mean(v)) if v else None


def analyse(ratings, key, judge=None):
    """All the numbers of the pilot blind test, as a dict."""
    base = {c: d for c, d in key["clips"].items() if not d["repeat"]}

    def grades(n, p, s):
        return [
            ratings[n][c][0]
            for c, d in base.items()
            if d["pair"] == p and d["system"] == s and ratings[n][c][0] is not None
        ]

    out = dict(n_clips=len(base), listeners=len(ratings), per_system={}, per_pair={})
    for s, _ in SYSTEMS:
        a = [x for p, _ in PAIRS for x in grades(0, p, s)]
        b = [x for p, _ in PAIRS for x in grades(1, p, s)]
        out["per_system"][s] = dict(
            listener1=mean_or_none(a), listener2=mean_or_none(b), mean=mean_or_none(a + b)
        )
    for p, _ in PAIRS:
        out["per_pair"][p] = {}
        for s, _ in SYSTEMS:
            a, b = grades(0, p, s), grades(1, p, s)
            out["per_pair"][p][s] = dict(
                listener1=a[0] if a else None,
                listener2=b[0] if b else None,
                mean=mean_or_none(a + b),
            )
    x = [ratings[0][c][0] for c in base]
    y = [ratings[1][c][0] for c in base]
    both = [(u, v) for u, v in zip(x, y) if u is not None and v is not None]
    out["spearman"] = (
        float(spearmanr([u for u, _ in both], [v for _, v in both])[0]) if len(both) > 2 else None
    )
    out["clips_rated_by_both"] = len(both)
    out["repeats"] = {}
    all_gaps = []
    for p, _ in PAIRS:
        rep = [c for c, d in key["clips"].items() if d["repeat"] and d["pair"] == p][0]
        orig = [c for c, d in base.items() if d["clip"] == key["clips"][rep]["clip"]][0]
        gaps = [
            (
                abs(ratings[n][rep][0] - ratings[n][orig][0])
                if ratings[n][rep][0] is not None and ratings[n][orig][0] is not None
                else None
            )
            for n in (0, 1)
        ]
        out["repeats"][p] = dict(
            system=key["clips"][rep]["system"], listener1=gaps[0], listener2=gaps[1]
        )
        all_gaps += [g for g in gaps if g is not None]
    out["mean_repeat_gap"] = mean_or_none(all_gaps)
    if judge:
        out["judge"] = {}
        for s, _ in SYSTEMS:
            v = [m for m in judge.values() if m["systeme"] == s]
            out["judge"][s] = {
                k: float(np.nanmean([m[k] for m in v if m[k] is not None]))
                for k, _ in JUDGE_MEASURES
            }
        out["order_by"] = {
            k: " > ".join(sorted([s for s, _ in SYSTEMS], key=lambda s: sign * out["judge"][s][k]))
            for k, sign in JUDGE_MEASURES
        }
        mean_grade = {
            s: np.mean([x for p, _ in PAIRS for n in (0, 1) for x in grades(n, p, s)] or [np.nan])
            for s, _ in SYSTEMS
        }
        out["order_by"]["listeners"] = " > ".join(
            sorted([s for s, _ in SYSTEMS], key=lambda s: -mean_grade[s])
        )
    return out


def markdown(r):
    names = dict(SYSTEMS)
    L = [
        "# Pilot blind test: results",
        "",
        f"n = {r['n_clips']} clips, {r['listeners']} listeners (the two authors), 3 pairs.",
        "",
        "## Per system (mean of the 3 pairs)",
        "",
        "| System | Listener 1 | Listener 2 | Mean |",
        "|---|---|---|---|",
    ]
    for s, d in r["per_system"].items():
        L.append(
            f"| {s}, {names[s]} | {fmt(d['listener1'])} | {fmt(d['listener2'])} | {fmt(d['mean'])} |"
        )
    for p, title in PAIRS:
        L += [
            "",
            f"## {title}",
            "",
            "| System | Listener 1 | Listener 2 | Mean |",
            "|---|---|---|---|",
        ]
        for s, d in r["per_pair"][p].items():
            L.append(f"| {s} | {fmt(d['listener1'])} | {fmt(d['listener2'])} | {fmt(d['mean'])} |")
    L += [
        "",
        "## Agreement between listeners",
        "",
        f"- Spearman on the 12 clips: {fmt(r['spearman'])} ({r['clips_rated_by_both']} clips rated by both).",
    ]
    for p, title in PAIRS:
        d = r["repeats"][p]
        L.append(
            f"- Repeat {title} (system {d['system']}): gap listener 1 = {fmt(d['listener1'])}, listener 2 = {fmt(d['listener2'])}."
        )
    L.append(f"- Mean gap over the 3 repeats (2 listeners): {fmt(r['mean_repeat_gap'])}.")
    if "judge" in r:
        L += [
            "",
            "## The judge and the change of timbre on the 12 clips",
            "",
            "Mean over the 3 pairs. Judge: higher = junction judged better. Timbre: higher = larger change inside the zone.",
            "",
            "| System | J entry | J arrival | J inside, min | Timbre max |",
            "|---|---|---|---|---|",
        ]
        for s, d in r["judge"].items():
            L.append(
                f"| {s}, {names[s]} | {fmt(d['J_entree'])} | {fmt(d['J_arrivee'])} | {fmt(d['J_dedans_min'])} | {fmt(d['timbre_max'])} |"
            )
        L += ["", "Order of the systems by each measure (best first):"] + [
            f"- {k}: {v}" for k, v in r["order_by"].items()
        ]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--ratings", nargs=2, required=True, help="CSV of listener 1 and listener 2")
    ap.add_argument("--key", required=True)
    ap.add_argument("--judge", help="output of judge_on_clips.py")
    ap.add_argument("--out", default=str(ROOT / "results/extras/07_pilot_blind_test"))
    a = ap.parse_args()
    r = analyse(
        [read_ratings(f) for f in a.ratings],
        json.load(open(a.key)),
        json.load(open(a.judge)) if a.judge and Path(a.judge).exists() else None,
    )
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    json.dump(r, open(out / "blind_test_results.json", "w"), indent=1, ensure_ascii=False)
    (out / "blind_test_results.md").write_text(markdown(r), encoding="utf-8")
    print(markdown(r))


if __name__ == "__main__":
    main()
