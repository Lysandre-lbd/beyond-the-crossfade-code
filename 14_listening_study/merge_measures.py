"""Merge the measure files written by 13_metrics on the study excerpts into one {excerpt file: {measure: value}} table,
the form analyse_answers.py reads (--measures). Lists and dicts are left out.

    python merge_measures.py <measure folder> <output.json>
"""

import json
import sys
from pathlib import Path


def merge(folder):
    out = {}
    for f in sorted(Path(folder).glob("*.json")):
        d = json.load(open(f))
        for clip_id, values in (d.get("values") or d.get("valeurs") or {}).items():
            # clip ids end with the excerpt name without extension (study/<page>/<name>)
            out.setdefault(clip_id.split("/")[-1] + ".mp3", {}).update(
                {k: x for k, x in values.items() if not isinstance(x, (list, dict))}
            )
    return out


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("usage: python merge_measures.py <measure folder> <output.json>", file=sys.stderr)
        sys.exit(2)
    table = merge(sys.argv[1])
    json.dump(table, open(sys.argv[2], "w"), indent=1, ensure_ascii=False)
    print(len(table), "excerpts")
