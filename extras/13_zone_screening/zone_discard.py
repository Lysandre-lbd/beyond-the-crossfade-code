"""Uses 3 and 4: can a measure discard the failed renders, and which measure answers which defect?

Input: a table of classes, one row per clip and per comparison ("set"): columns set, clip_id, pair, good (1 = good, 0 = bad).
  - sets named "defect_<name>" (use 4), <name> being one of zone_common.DEFECTS: clips that carry the defect against good clips;
  - every other set goes to the discard table (use 3).
The measures are read from one or several measure folders (*_measure.py scripts, zone_gates.py).
For each set and each measure: the three numbers and the verdict of zone_common.py.

    python zone_discard.py --classes <classes CSV> --measures <folder> [<folder> ...] --out <folder>
"""

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

# common.py, demucs_stems.py and zone_common.py are in 13_metrics
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "13_metrics"))
import zone_common as K  # noqa

DEFECT_PREFIX = "defect_"
SHOWN_PER_SET = 8  # rows per set in the Markdown summary (the CSV has them all)


def read_classes(table):
    """{set: ([{"id", "pair"}], {id: is_good})}, sets in file order."""
    sets = defaultdict(lambda: ([], {}))
    for row in csv.DictReader(open(table, encoding="utf-8")):
        clips, is_good = sets[row["set"]]
        clips.append(dict(id=row["clip_id"], pair=row["pair"]))
        is_good[row["clip_id"]] = row["good"] == "1"
    return sets


def tables(sets, values):
    """(discard rows, defect rows), each row tagged with its set."""
    discard, defects = [], []
    for name, (clips, is_good) in sets.items():
        # the same three numbers for every set: only the definition of "good" and "bad" changes
        rows = K.discard_table(clips, values, is_good)
        for r in rows:
            r["set"] = name
        if name.startswith(DEFECT_PREFIX):
            # per defect, a measure that was not expected to answer can still pass: keep the expectation next to the result
            defect = name[len(DEFECT_PREFIX) :]
            for r in rows:
                r["expected_for_this_defect"] = K.expected_for(r["key"], defect)
            defects += rows
        else:
            discard += rows
    return discard, defects


def write_csv(rows, path):
    rows = K.rounded(rows)
    if not rows:
        return
    first = ["set"] + [k for k in rows[0] if k != "set"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=first)
        w.writeheader()
        w.writerows(rows)


def summary(rows, title):
    """Markdown: per set, the measures that pass, then the ones closest to the criterion."""
    fmt = lambda v: "-" if v is None else f"{v:.2f}"  # noqa
    lines = [
        f"# {title}",
        "",
        f"Criterion: AUC >= {K.AUC_ALL_MIN} on all clips and >= {K.AUC_PAIR_MIN} within a same pair, in the expected direction.",
        "",
    ]
    by_set = defaultdict(list)
    for r in rows:
        by_set[r["set"]].append(r)
    for name, R in by_set.items():
        n_good, n_bad = max(r["n_good"] for r in R), max(r["n_bad"] for r in R)
        too_few = sum(not r["enough_clips"] for r in R)
        # a row with fewer than 10 clips in a class is not read
        R = [r for r in R if r["enough_clips"]]
        passing = [r["key"] for r in R if r["discards"]]
        lines += [
            f"## {name}: {n_bad} bad against {n_good} good",
            "",
            "Measures that pass: "
            + (", ".join(f"`{k}`" for k in passing) if passing else "none")
            + "."
            + (
                f" {too_few} rows have fewer than {K.MIN_PER_CLASS} clips in a class and are not read."
                if too_few
                else ""
            ),
            "",
            "| Measure | Key | AUC, all | AUC, same pair (comparisons) | Bad discarded at 90 % of good | Discards |",
            "|---|---|---|---|---|---|",
        ]
        # closest to the criterion = the smaller of the two areas, each divided by its threshold
        closest = sorted(
            R,
            key=lambda r: -min(
                (r["auc_all"] or 0) / K.AUC_ALL_MIN, (r["auc_within_pair"] or 0) / K.AUC_PAIR_MIN
            ),
        )
        for r in closest[:SHOWN_PER_SET]:
            share = (
                "-"
                if r["bad_discarded_at_90"] is None
                else f"{100 * r['bad_discarded_at_90']:.0f} %"
            )
            lines.append(
                f"| {r['measure']} | `{r['key']}` | {fmt(r['auc_all'])} | {fmt(r['auc_within_pair'])} ({r['within_pair_comparisons']}) | "
                f"{share} | {'**yes**' if r['discards'] else 'no'} |"
            )
        lines.append("")
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--classes", required=True, help="CSV: set, clip_id, pair, good")
    p.add_argument(
        "--measures",
        required=True,
        nargs="+",
        help="measure folders (a later one completes an earlier one)",
    )
    p.add_argument(
        "--out", required=True, help="folder for zone_discard.csv / .md and zone_defects.csv / .md"
    )
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    discard, defects = tables(read_classes(a.classes), K.load_measures(a.measures))
    write_csv(discard, out / "zone_discard.csv")
    write_csv(defects, out / "zone_defects.csv")
    (out / "zone_discard.md").write_text(
        summary(discard, "Use 3: which measure discards the failed renders"), encoding="utf-8"
    )
    (out / "zone_defects.md").write_text(
        summary(defects, "Use 4: which measure answers which defect"), encoding="utf-8"
    )
    print(
        len(discard),
        "discard rows;",
        len(defects),
        "defect rows; pass:",
        sorted({(r["set"], r["key"]) for r in discard + defects if r["discards"]}),
    )


if __name__ == "__main__":
    main()
