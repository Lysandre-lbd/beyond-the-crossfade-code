"""Choose one render among the seeds of one system at one exit, without listening.

Rule:
  1. among the seeds that pass their gates and are not duplicates, the highest Audiobox production quality (PQ) on the zone;
  2. if every passing seed is a duplicate, the duplicates stay in;
  3. if no seed passes, the least bad one (fewest failed gates, shortest drop-out, smallest entry jump, then PQ),
     flagged "no seed passes".

    python choose_render.py <records.json> [--out choice.json]
records.json: the renders of ONE system at ONE exit (a list, or a dictionary with the list under "renders"), each
{seed, passes, failed, hole_s, entry_jump_db, duplicate_of, pq_zone}. pq_zone is optional: without it a render is ranked last.
"""

import argparse
import json

MISSING_PQ = -1e9  # a render without PQ is ranked last within its group


def rank_key(r):
    """Sort key of the rule: 0 = passes and is not a duplicate, 1 = passes but duplicate, 2 = fails. PQ decreasing inside 0 and 1;
    inside 2: fewest failed gates, shortest drop-out, smallest entry jump (absolute), then PQ."""
    pq = r["pq_zone"] if r.get("pq_zone") is not None else MISSING_PQ
    if r["passes"] and not r.get("duplicate_of"):
        return (0, -pq)
    if r["passes"]:
        return (1, -pq)
    return (2, len(r["failed"]), r.get("hole_s") or 0, abs(r.get("entry_jump_db") or 0), -pq)


def choose(renders):
    """The kept render and the sentence that says which case of the rule applied."""
    passing = [r for r in renders if r["passes"]]
    fresh = [r for r in passing if not r.get("duplicate_of")]
    kept = sorted(renders, key=rank_key)[0]
    if fresh:
        rule = f"{len(fresh)} seed(s) of {len(renders)} pass the gates: the highest Audiobox PQ on the zone"
    elif passing:
        rule = f"{len(passing)} seed(s) of {len(renders)} pass the gates, all duplicates: kept, the highest Audiobox PQ on the zone"
    else:
        rule = f"NONE of the {len(renders)} seeds passes: the least bad by the gates (fewest gates, shortest drop-out, smallest entry jump, then PQ) — flagged"
    return dict(
        seed=kept["seed"],
        passes=bool(passing),
        rule=rule,
        failed_gates_of_kept=kept["failed"],
        pq_zone_of_kept=kept.get("pq_zone"),
        n_generated=len(renders),
        n_pass=len(passing),
        n_pass_not_duplicate=len(fresh),
        n_duplicates=sum(bool(r.get("duplicate_of")) for r in renders),
        n_missing_pq=sum(r.get("pq_zone") is None for r in renders),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("records")
    ap.add_argument("--out")
    a = ap.parse_args()
    d = json.load(open(a.records))
    c = choose(d["renders"] if isinstance(d, dict) else d)
    print(json.dumps(c, indent=1, ensure_ascii=False))
    if a.out:
        json.dump(c, open(a.out, "w"), indent=1, ensure_ascii=False)
