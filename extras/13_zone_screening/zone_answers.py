"""Read the listener's answers to the page of zone_page.py and turn them into classes for zone_discard.py.

The page exports one CSV (one row per clip heard): id, reponses ("faux=oui;quoi=fausses_notes+vide_ou_trou;qualite=3"), marks, comment.
With the key written by zone_page.py this script gives:
  - the agreement of the listener with their own earlier answers on the repeated clips;
  - the answers per announced class, per cell (gates x Audiobox PQ) and per system;
  - classes_page.csv: set "page_wrong_or_broken" (good = answered "no", bad = "yes") and one set "defect_<name>" per defect.
The first hearing of a repeated clip is the one that counts.

    python zone_answers.py --notes <CSV exported by the page> --key <key.json> --out <folder>
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

# The page is in French; its answer codes are translated here. (page code -> name used in zone_common.DEFECTS)
DEFECT_CODES = {
    "fausses_notes": "false_notes",
    "pas_en_rythme": "not_in_rhythm",
    "son_abime": "damaged_sound",
    "vide_ou_trou": "empty_or_hole",
    "voix_inventee": "invented_voice",
}
YES, NO = "oui", "non"


def read_notes(path):
    """{page file id: {"wrong": True/False/None, "defects": [...], "quality": 1-5 or None}}"""
    notes = {}
    for row in csv.DictReader(open(path, encoding="utf-8")):
        fields = dict(x.split("=", 1) for x in row["reponses"].split(";") if "=" in x)
        wrong = {YES: True, NO: False}.get(fields.get("faux"))
        defects = [DEFECT_CODES[d] for d in fields["quoi"].split("+")] if fields.get("quoi") else []
        notes[row["id"]] = dict(
            wrong=wrong,
            defects=defects,
            quality=int(fields["qualite"]) if fields.get("qualite") else None,
        )
    return notes


def hearings(key, notes):
    """{clip_id: [(key entry, answer), ...] in play order}, answered clips only."""
    by_clip = defaultdict(list)
    for entry in sorted(key, key=lambda e: e["position"]):
        answer = notes.get(entry["id"])
        if answer and answer["wrong"] is not None:
            by_clip[entry["clip_id"]].append((entry, answer))
    return by_clip


def self_agreement(by_clip):
    twice = [(h[0][1], h[1][1]) for h in by_clip.values() if len(h) > 1]
    gaps = [abs(a["quality"] - b["quality"]) for a, b in twice if a["quality"] and b["quality"]]
    return dict(
        clips_heard_twice=len(twice),
        same_wrong_or_broken=sum(a["wrong"] == b["wrong"] for a, b in twice),
        mean_quality_gap=float(np.mean(gaps)) if gaps else None,
    )


def by_group(first, field):
    """Answers grouped by a field of the key (class, cell or system)."""
    groups = defaultdict(list)
    for entry, answer in first:
        groups[str(entry[field])].append(answer)
    out = {}
    for name, answers in sorted(groups.items()):
        quality = [a["quality"] for a in answers if a["quality"]]
        defects = defaultdict(int)
        for a in answers:
            for d in a["defects"]:
                defects[d] += 1
        out[name] = dict(
            clips=len(answers),
            wrong_or_broken=sum(a["wrong"] for a in answers),
            mean_quality=float(np.mean(quality)) if quality else None,
            defects=dict(defects),
        )
    return out


def classes(first):
    rows = [
        ("page_wrong_or_broken", e["clip_id"], e["pair"], int(not a["wrong"])) for e, a in first
    ]
    for defect in DEFECT_CODES.values():
        rows += [
            (f"defect_{defect}", e["clip_id"], e["pair"], 0)
            for e, a in first
            if defect in a["defects"]
        ]
        rows += [
            (f"defect_{defect}", e["clip_id"], e["pair"], 1) for e, a in first if not a["wrong"]
        ]
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--notes", required=True, help="the CSV exported by the page")
    p.add_argument("--key", required=True, help="the key written by zone_page.py")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    by_clip = hearings(json.load(open(a.key))["clips"], read_notes(a.notes))
    first = [h[0] for h in by_clip.values()]  # the first hearing of each clip counts
    summary = dict(
        clips_answered=len(first),
        listeners=1,
        self_agreement=self_agreement(by_clip),
        by_announced_class=by_group(first, "class"),
        by_cell=by_group(first, "cell"),
        by_system=by_group(first, "system"),
    )
    json.dump(summary, open(out / "zone_answers.json", "w"), indent=1)
    with open(out / "classes_page.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["set", "clip_id", "pair", "good"])
        w.writerows(classes(first))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
