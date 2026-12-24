"""Cut every render around its zone (8 s of A before, the zone, 8 s of B after) and write the clip table that the Audiobox
measure of 13_metrics reads, so that the renders can be ranked by production quality on the zone.

    python 11_selection/candidates.py --records work/census/records.json --out work/census/candidates [--series census]
    then, in the environment with audiobox_aesthetics:
    python 13_metrics/audiobox_measure.py --clips work/census/candidates/candidates.csv --out work/census/measures
"""

import argparse
import csv
import json
from pathlib import Path

import soundfile as sf

# ---- settings
BEFORE_S, AFTER_S = 8.0, 8.0  # A before and B after the zone in each candidate
SERIES = "census"  # first part of the clip id "<series>/<system>_<pair>_s<k>/g<seed>"


def cut(record):
    """The candidate: the render from 8 s before its zone to 8 s after, and its sample rate."""
    y, sr = sf.read(record["file"], dtype="float32", always_2d=True)
    i0, i1 = int(round((record["zone_start_s"] - BEFORE_S) * sr)), int(
        round((record["zone_end_s"] + AFTER_S) * sr)
    )
    return y[max(0, i0) : i1], sr


def clip_row(series, key, system, record, path, duration_s):
    page = f"{system}_{key}_s{record['k']}"
    return dict(
        clip_id=f"{series}/{page}/g{record['seed']}",
        file=str(path),
        zone_start_s=BEFORE_S,
        zone_end_s=round(BEFORE_S + record["zone_end_s"] - record["zone_start_s"], 4),
        duration_s=round(duration_s, 4),
        pair=key,
        family=system,
        zone_generated=1,
    )


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--records", required=True, help="output of 15_census/collect.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--series", default=SERIES)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for key, systems in json.load(open(a.records))["records"].items():
        for system, records in systems.items():
            for r in records:
                f = out / f"{system}_{key}_s{r['k']}_g{r['seed']}.wav"
                if not f.exists():
                    y, sr = cut(r)
                    sf.write(f, y, sr, subtype="FLOAT")
                rows.append(clip_row(a.series, key, system, r, f.name, sf.info(f).duration))
    with open(out / "candidates.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(len(rows), "candidates ->", out / "candidates.csv")


if __name__ == "__main__":
    main()
