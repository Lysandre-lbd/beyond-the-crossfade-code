"""One record per render, for every pair, system and exit of the plan: seed, file, zone, passes or not, failed gates,
drop-out (`hole_s`), entry jump, duplicate, Audiobox production quality (PQ) on the zone.

Read from the `results_<arm>.json` of the generation steps: F from 06_full_system (arm "lora" with a pair model, "pre"
without); G and P from 03_pretrained/hole_repaint.py, one file per pair and exit k. The French field
names of our first result files (see 13_metrics/common.py), with one G/P file per pair, are also read.

    python collect.py --plan plan.json --f-results "work/pairs/{key}/06_full_system/s{k}/results_{arm}.json" \
        --gp-results "work/pairs/{key}/{system_dir}/s{k}/results_{arm}.json" [--gp-root <dir>] \
        [--duplicates duplicates.json] [--audiobox audiobox.json] [--series census] --out records.json
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "11_selection"))
from duplicates import duplicates_of  # noqa

# ---- settings
SYSTEMS = ("F", "P", "G")
SERIES = "census"  # Audiobox values are keyed "<series>/<system>_<pair>_s<k>/g<seed>"
# step folder of each system alone, for the {system_dir} pattern field
SYSTEM_DIRS = {"G": "03_pretrained", "P": "05_pair_model"}
PQ_FIELD = "ab_PQ_Z"  # Audiobox production quality measured on the zone only


def pick(r, english, alternative):
    """Field of the record r under its English name, else under its French name (see 13_metrics/common.py)."""
    return r.get(english, r.get(alternative))


def full_system_records(path):
    """F renders of one exit; their duplicates come from the full system itself (`duplicate_of`)."""
    if not path.exists():
        return None
    doc = json.load(open(path))
    out = []
    for r in doc.get("rendus", doc.get("renders", [])):
        f = pick(r, "file", "fichier")
        if not f:
            continue
        if not str(f).startswith("/"):
            f = str(path.parent / f"final_{doc.get('arm', '')}" / f)
        out.append(
            dict(
                seed=pick(r, "seed", "graine"),
                file=f,
                zone_start_s=float(r["zone_s"][0]),
                zone_end_s=float(r["zone_s"][1]),
                passes=bool(pick(r, "passes", "passe")),
                failed=pick(r, "failed", "portes") or [],
                hole_s=pick(r, "hole_s", "paz_s") or 0,
                entry_jump_db=abs(pick(r, "entry_jump_db", "saut_entree_db") or 0),
                duplicate_of=pick(r, "duplicate_of", "doublon_de"),
            )
        )
    return out


def alone_records(path, pair_exit, root):
    """G or P renders of one exit, in either layout: one file per pair and exit, or one file per
    pair with one entry per "<A>-<B>_s<k>". Duplicates are filled in later."""
    if not path.exists():
        return None
    doc = json.load(open(path))
    if "renders" in doc:
        zs, ze = float(doc["zone_start_s"]), float(doc["zone_end_s"])
        fin = path.parent / f"final_{doc.get('arm', '')}"
        return [
            dict(
                seed=r["seed"],
                file=str(fin / r["file"]),
                zone_start_s=zs,
                zone_end_s=ze,
                passes=bool(r["passes"]),
                failed=r.get("failed") or [],
                hole_s=r.get("hole_s") or 0,
                entry_jump_db=abs(
                    ((r.get("splices") or {}).get("exit_of_a") or {}).get("gap_db") or 0
                ),
                duplicate_of=None,
            )
            for r in doc["renders"]
            if r.get("file")
        ]
    d = doc.get(pair_exit)
    if not d:
        return None

    def where(f):
        return f if str(f).startswith("/") else str(Path(root) / f)

    return [
        dict(
            seed=r["graine"],
            file=where(r["fichier"]),
            zone_start_s=float(d["debut_zone_s"]),
            zone_end_s=float(d["fin_zone_s"]),
            passes=bool(r["passe"]),
            failed=r.get("portes") or [],
            hole_s=r.get("passage_a_zero_s") or 0,
            entry_jump_db=abs(
                (r.get("collures") or {}).get("sortie_de_A", {}).get("ecart_db") or 0
            ),
            duplicate_of=None,
        )
        for r in d["graines_resultats"]
        if r.get("fichier")
    ]


def systems_of(pair):
    """P only exists where the pair has its own model."""
    return [s for s in SYSTEMS if s != "P" or pair["has_model"]]


def collect(plan, f_pattern, gp_pattern, gp_root, duplicates, audiobox, series=SERIES):
    """records[key][system] = list of renders, each with its exit k and its PQ; G and P duplicates computed if absent."""
    out = {}
    for pair in plan["pairs"]:
        key = pair["key"]
        arm = "lora" if pair["final_model"] else "pre"
        out[key] = {}
        for s in systems_of(pair):
            rows = []
            for e in pair["exits"]:
                k = e["k"]
                if s == "F":
                    L = full_system_records(Path(f_pattern.format(key=key, k=k, arm=arm)))
                else:
                    L = alone_records(
                        Path(
                            gp_pattern.format(
                                key=key,
                                system=s,
                                system_dir=SYSTEM_DIRS[s],
                                k=k,
                                arm="lora" if s == "P" else "pre",
                            )
                        ),
                        f"{key}_s{k}",
                        gp_root,
                    )
                    group = f"{s}/{key}_s{k}"
                    if L and len(duplicates.get(group, {})) < len(
                        L
                    ):  # not computed yet: compute from the audio
                        duplicates[group] = duplicates_of(L)
                    for r in L or []:
                        r["duplicate_of"] = duplicates.get(group, {}).get(str(r["seed"]))
                for r in L or []:
                    r["k"] = k
                    r["pq_zone"] = (
                        audiobox.get(f"{series}/{s}_{key}_s{k}/g{r['seed']}") or {}
                    ).get(PQ_FIELD)
                    rows.append(r)
            out[key][s] = rows
    return out


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--plan", required=True)
    ap.add_argument("--f-results", required=True, help="pattern with {key}, {k}, {arm}")
    ap.add_argument(
        "--gp-results",
        required=True,
        help="pattern with {key}, {system}, and optionally {system_dir}, {k}, {arm}",
    )
    ap.add_argument("--gp-root", default=".", help="folder that relative G/P file names start from")
    ap.add_argument(
        "--duplicates",
        help="G/P duplicates already computed (JSON); missing groups are computed from the audio",
    )
    ap.add_argument(
        "--audiobox", help="Audiobox values on the zone (JSON with a 'valeurs' or 'values' table)"
    )
    ap.add_argument("--series", default=SERIES, help="clip id prefix used by candidates.py")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    plan = json.load(open(a.plan))
    dup = json.load(open(a.duplicates)) if a.duplicates and Path(a.duplicates).exists() else {}
    ab = json.load(open(a.audiobox)) if a.audiobox and Path(a.audiobox).exists() else {}
    ab = ab.get("valeurs", ab.get("values", {}))
    records = collect(plan, a.f_results, a.gp_results, a.gp_root, dup, ab, a.series)
    json.dump(dict(records=records, duplicates=dup), open(a.out, "w"), indent=1, ensure_ascii=False)
    print(sum(len(v) for r in records.values() for v in r.values()), "renders ->", a.out)


if __name__ == "__main__":
    main()
