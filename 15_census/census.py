"""The census: for every pair and system, how many renders pass their checks, how many are duplicates, how many invent
a voice, and the best Audiobox production quality (PQ) on the zone. Then M: the number of pairs where the full system
gives at least one passing render. Also the picks for a demonstration folder (two chosen, two at random among those
that pass, the worst), as a list: no audio is copied.

    python census.py --plan plan.json --records records.json --out-dir <folder>
writes census.json, census.md and demo_picks.json in <folder>.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "11_selection"))
from choose_render import rank_key  # noqa

# ---- settings
SYSTEMS = ("F", "P", "G")  # F full system, P pair model alone, G pretrained model alone
CHOSEN = 2  # "chosen": the first two of the ranking
AT_RANDOM = 2  # "at random": two among the passing ones outside the first two
RANDOM_SEED = 108
SYSTEM_NAMES = {"F": "Full system", "P": "Pair model alone", "G": "Pretrained alone"}


def invents_voice(r):
    """A failed gate that mentions a voice ('voice', or 'voix' in our first result files, see 13_metrics/common.py)."""
    return any("voix" in g or "voice" in g for g in r["failed"])


def system_row(renders):
    """Counts and PQ of one system on one pair."""
    pq = [r["pq_zone"] for r in renders if r["pq_zone"] is not None]
    return dict(
        n=len(renders),
        passing=sum(r["passes"] for r in renders),
        passing_not_duplicate=sum(r["passes"] and not r["duplicate_of"] for r in renders),
        duplicates=sum(bool(r["duplicate_of"]) for r in renders),
        invented_voice=sum(invents_voice(r) for r in renders),
        best_pq=max(pq) if pq else None,
        median_pq=float(np.median(pq)) if pq else None,
        missing_pq=len(renders) - len(pq),
    )


def demo_picks(pair, system, renders, rng):
    """Two chosen, two at random among the other passing ones, and the last of the ranking."""
    ordered = sorted(renders, key=rank_key)
    top = ordered[:CHOSEN]
    rest = [r for r in ordered[CHOSEN:] if r["passes"]]
    drawn = (
        [
            rest[i]
            for i in sorted(rng.choice(len(rest), size=min(AT_RANDOM, len(rest)), replace=False))
        ]
        if rest
        else []
    )
    taken = {id(r) for r in top + drawn}
    worst = [r for r in ordered if id(r) not in taken][-1:]
    out = []
    for category, group in (("chosen", top), ("random", drawn), ("worst", worst)):
        for i, r in enumerate(group, 1):
            out.append(
                dict(
                    pair=pair["key"],
                    system=system,
                    category=category,
                    rank_in_category=i,
                    exit=r["k"],
                    seed=r["seed"],
                    passes=r["passes"],
                    duplicate_of=r["duplicate_of"],
                    failed=r["failed"],
                    pq_zone=r["pq_zone"],
                )
            )
    return out


def census(plan, records):
    rng = np.random.default_rng(RANDOM_SEED)
    rows, picks = [], []
    for pair in plan["pairs"]:
        row = dict(
            n=pair["n"],
            pair=f"{pair['title_A']} → {pair['title_B']}",
            key=pair["key"],
            category=pair["category"],
            has_model=bool(pair["has_model"]),
            exits=len(pair["exits"]),
        )
        for s in SYSTEMS:
            if s == "P" and not pair["has_model"]:
                continue
            renders = records.get(pair["key"], {}).get(s) or []
            if not renders:
                row[s] = dict(n=0)
                continue
            row[s] = system_row(renders)
            picks += demo_picks(pair, s, renders, rng)
        rows.append(row)
    m_full = sum(1 for r in rows if r.get("F", {}).get("passing", 0) > 0)
    m_pretrained = sum(1 for r in rows if r.get("G", {}).get("passing", 0) > 0)
    m_pair_model = sum(1 for r in rows if r.get("P", {}).get("passing", 0) > 0)
    return (
        dict(
            rows=rows,
            M_full_system=m_full,
            M_pretrained=m_pretrained,
            M_pair_model=m_pair_model,
            pairs_with_model=sum(r["has_model"] for r in rows),
            N=len(rows),
        ),
        picks,
    )


def cell(d):
    if not d or not d.get("n"):
        return "—"
    s = f"{d['passing']}/{d['n']} ({d['duplicates']} duplicates, voice {d['invented_voice']}"
    return s + (f", best PQ {d['best_pq']:.2f})" if d.get("best_pq") is not None else ")")


def markdown(c):
    lines = [
        "# Census: the chain with nobody in the loop",
        "",
        f"On {c['N']} pairs, the full system gives, with no intervention, at least one render that passes its checks on "
        f"**{c['M_full_system']}**; the pretrained model alone on **{c['M_pretrained']}**; the pair model alone on "
        f"**{c['M_pair_model']}** of the {c['pairs_with_model']} pairs that have one.",
        "Passing the checks is not sounding good: nobody listened to these renders.",
        "",
        "Each cell: renders passing / renders (duplicates at 0.94, renders with an invented voice, best Audiobox PQ on the zone).",
        "",
        "| n | Pair | Category | Pair model | "
        + " | ".join(SYSTEM_NAMES[s] for s in SYSTEMS)
        + " |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in c["rows"]:
        lines.append(
            f"| {r['n']} | {r['pair']} | {r['category']} | {'yes' if r['has_model'] else 'no'} | "
            + " | ".join(cell(r.get(s)) for s in SYSTEMS)
            + " |"
        )
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--plan", required=True)
    ap.add_argument("--records", required=True, help="output of collect.py")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    c, picks = census(json.load(open(a.plan)), json.load(open(a.records))["records"])
    json.dump(c, open(out / "census.json", "w"), indent=1, ensure_ascii=False)
    json.dump(
        dict(rule=__doc__, picks=picks),
        open(out / "demo_picks.json", "w"),
        indent=1,
        ensure_ascii=False,
    )
    (out / "census.md").write_text(markdown(c), encoding="utf-8")
    print(markdown(c))


if __name__ == "__main__":
    main()
