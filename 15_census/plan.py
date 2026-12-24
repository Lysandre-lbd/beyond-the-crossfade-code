"""Write the census plan: for each pair, up to two exits from A, one arrival in B, and the seeds of every system.

Inputs: a pairs file (see config.example.json) and one cut-points file per pair (--places): the `choice.json` of
10_choosing (work/pairs/<A>-<B>/choice.json) or `<places_dir>/<A>-<B>.json` with the French field names of our first result files (see 13_metrics/common.py).

    python plan.py --pairs config.example.json --places work/pairs --songs work/songs --out work/census/plan.json
"""

import argparse
import json
from pathlib import Path

# ---- settings
MAX_EXITS = 2  # at most 2 feasible exits per pair
RENDERS_PER_SYSTEM = 6  # renders per pair and per generated system
SEED_BASE = 2_080_000  # seeds = 2 080 000 + 1000·system + 100·pair number + 10·exit + 1..n
# F full system, G pretrained alone, P pair model alone
SYSTEM_SEED_DIGIT = {"F": 1, "G": 4, "P": 5}


def song_tempo(folder):
    """song.json "tempo" when given, else the tempo of 10_choosing/song.py. Only written into the plan."""
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "10_choosing"))
    try:
        from song import load_song
    finally:
        sys.path.pop(0)
    return load_song(folder).tempo


def from_choice(doc, songs_dir):
    """choice.json of 10_choosing -> the fields the plan reads (under their French names, see 13_metrics/common.py)."""

    def card(song):
        f = Path(songs_dir) / song / "song.json" if songs_dir else None
        c = json.load(open(f)) if f and f.exists() else {}
        if f and f.exists() and c.get("tempo") is None:
            c["tempo"] = song_tempo(Path(songs_dir) / song)
        return c

    a, b = card(doc["a"]), card(doc["b"])
    ck = doc["checks"]
    trials = [
        dict(
            realisable=e["feasible"],
            guide_propre=e.get("clean_guide"),
            sortie_s=e["exit_s"],
            type=e["kind"],
            pause_apres_sortie_s=e["pause_after_exit_s"],
            portes_sur_le_guide=e.get("gates_on_guide"),
            paz_guide_s=e.get("zero_passage_on_guide_s"),
            rampe=e.get("ramp"),
        )
        for e in doc["candidates"]
    ]
    return dict(
        essais=trials,
        titre_A=a.get("title", doc["a"]),
        titre_B=b.get("title", doc["b"]),
        tempo_A=a.get("tempo"),
        tempo_B=b.get("tempo"),
        arrivee_s=doc["arrival_s"],
        regle_arrivee=ck["arrival_rule"],
        mots_de_B_coupes_a_l_arrivee=ck["words_of_b_cut_at_arrival"],
    )


def read_places(places_dir, key, songs_dir=None):
    """The cut points of one pair: work/pairs/<key>/choice.json, else <places_dir>/<key>.json."""
    choice = Path(places_dir) / key / "choice.json"
    if choice.exists():
        return from_choice(json.load(open(choice)), songs_dir)
    return json.load(open(Path(places_dir) / f"{key}.json"))


def feasible_exits(places):
    """Feasible exits, clean guides first, then in the order tried (stable sort)."""
    feasible = [e for e in places["essais"] if e["realisable"]]
    return sorted(feasible, key=lambda e: not e.get("guide_propre"))[:MAX_EXITS]


def seeds(system, pair_number, exit_number, per_exit):
    """The seeds of one system at one exit."""
    base = SEED_BASE + 1000 * SYSTEM_SEED_DIGIT[system] + 100 * pair_number + 10 * exit_number
    return [base + j for j in range(1, per_exit + 1)]


def plan_pair(number, pair, places):
    """One pair of the plan: its exits, arrival, model and seeds."""
    exits = feasible_exits(places)
    has_model = bool(pair.get("pair_model"))
    # 3 per exit if there are 2 exits, 6 if there is 1; a pair without a feasible exit stays in the plan with no render
    per_exit = RENDERS_PER_SYSTEM // len(exits) if exits else 0
    rows = []
    for k, e in enumerate(exits, 1):
        rows.append(
            dict(
                k=k,
                exit_s=e["sortie_s"],
                kind=e["type"],
                pause_after_exit_s=e["pause_apres_sortie_s"],
                clean_guide=bool(e.get("guide_propre")),
                gates_on_guide=e["portes_sur_le_guide"],
                guide_zero_gap_s=e.get("paz_guide_s"),
                tempo_ramp=e.get("rampe"),
                seeds_F=seeds("F", number, k, per_exit),
                seeds_G=seeds("G", number, k, per_exit),
                seeds_P=seeds("P", number, k, per_exit) if has_model else [],
            )
        )
    a, b = pair["key"].split("-")
    return dict(
        n=number,
        key=pair["key"],
        A=a,
        B=b,
        title_A=places["titre_A"],
        title_B=places["titre_B"],
        tempo_A=places["tempo_A"],
        tempo_B=places["tempo_B"],
        category=pair["category"],
        styles=pair["styles"],
        arrival_s=places["arrivee_s"],
        arrival_rule=places["regle_arrivee"],
        words_of_B_cut_at_arrival=places["mots_de_B_coupes_a_l_arrivee"],
        exits_tried=len(places["essais"]),
        exits_feasible=sum(e["realisable"] for e in places["essais"]),
        final_model=pair.get("final_model") or pair.get("pair_model"),
        pair_model=pair.get("pair_model"),
        has_model=has_model,
        exits=rows,
    )


def build_plan(pairs_file, places_dir, songs_dir=None):
    pairs = json.load(open(pairs_file))["pairs"]
    out = []
    for n, pair in enumerate(pairs, 1):
        out.append(plan_pair(n, pair, read_places(places_dir, pair["key"], songs_dir)))
    return dict(written="before any generation", pairs=out)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--pairs", required=True)
    ap.add_argument(
        "--places",
        required=True,
        help="work/pairs (choice.json of 10_choosing) or a folder of cut-points files in the alternative key layout",
    )
    ap.add_argument("--songs", help="song folders (titles), when reading choice.json")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    plan = build_plan(a.pairs, a.places, a.songs)
    json.dump(plan, open(a.out, "w"), indent=1, ensure_ascii=False)
    for c in plan["pairs"]:
        print(
            c["n"],
            c["key"],
            c["category"],
            "model" if c["has_model"] else "no model",
            [(e["exit_s"], e["clean_guide"]) for e in c["exits"]],
            "->",
            c["arrival_s"],
        )


if __name__ == "__main__":
    main()
