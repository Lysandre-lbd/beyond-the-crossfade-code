"""Choose the cut points of one pair A → B: the arrival in B, the exits of A in the order of the rules, each checked dry (no generation)
until two clean guides are found. Writes work/pairs/<A>-<B>/choice.json, read by every later step.

Usage (from the repository root):
  python 10_choosing/choose.py --songs work/songs --pair song18-song22 [--pair A-B ...] [--out work/pairs]
  python 10_choosing/choose.py --songs work/songs --rank-pairs            # tier of every ordered pair of the songs in work/songs
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE)]
from pair_ready import pair_tier, per_beat_chroma, rank_pairs, song_card  # noqa
from places import CROSSFADE_PAUSE_S, arrival_in_b, describe_b_start, ranked_exits, words_at  # noqa
from song import load_song  # noqa

MAX_CLEAN = 2  # keep up to 2 exits whose guide is clean
MORE_AFTER_FIRST = 8  # at most 8 more candidates after the first pass
EXITS_FOR_GENERATION = 2  # at most 2 feasible exits per pair, clean guides first

RULES = dict(
    arrival="last bar start of B's intro on a vocal silence (B's voice ≤ −35 dB over [t − 0.2, t + 0.02] s), before B's first voice − 0.3 s, at most 10 s in; "
    "otherwise B's first beat",
    exit_candidates="end of a sung phrase after 40 s with 40 s of A left; leave at the first bar start before the voice resumes where A's voice is ≤ −40 dB over "
    "40 ms; at most 4 per third of A, longest pause first; plus the end of A's bridge when the voice is off there",
    exit_filters="no timestamped word of A overlaps the exit (±20 ms); not within ±1 s of a passage marked never to cut; the 9 bars around the exit within 10 % of "
    "the song's median bar",
    order=f"exits where A's voice stays silent ≥ {CROSSFADE_PAUSE_S} s first (an 8 s crossfade there cuts no phrase), then the longest pause, then the earliest",
    dry_check="each exit in order: build the skeleton (06_full_system), assemble the guide itself as if generated, run the gates without the voice gate; "
    "stop at the first clean guide, then go on over at most 8 more phrase-end exits until 2 are clean",
    kept_for_generation="at most 2 feasible exits, clean guides first, then in the order tried",
    least_bad_if_no_clean_guide="feasible; a pause ≥ 8.5 s first; then the fewest failed skeleton checks; then the fewest gates; then the shortest drop-out",
)


def trial(A, B, d, T, check):
    """Run the dry check on one candidate exit and keep its verdict with the description of the exit."""
    v = check(A, B, d["exit_s"], T)
    e = dict(
        exit_s=round(float(d["exit_s"]), 3),
        voice_end_s=d["voice_end_s"],
        voice_resume_s=d["voice_resume_s"],
        pause_after_exit_s=d["pause_after_exit_s"],
        kind=d["kind"],
        **v,
    )
    print(
        f"{A.id}-{B.id} exit {e['exit_s']:.2f} (pause {e['pause_after_exit_s']:.1f} s): "
        + (
            "infeasible: " + str(v.get("reason"))[:100]
            if not v["feasible"]
            else f"gates on the guide: {v['gates_on_guide'] or 'none'}"
        ),
        flush=True,
    )
    return e


def least_bad(trials):
    """When no guide is clean: the least bad feasible exit, flagged."""
    ok = [e for e in trials if e["feasible"]]
    if not ok:
        return None
    best = sorted(
        ok,
        key=lambda e: (
            e["pause_after_exit_s"] < CROSSFADE_PAUSE_S,
            len(e["failed_skeleton_checks"]),
            len(e["gates_on_guide"]),
            e["zero_passage_on_guide_s"] or 0,
        ),
    )[0]
    return dict(best, flagged="no clean guide: the least bad exit")


def choose_places(A, B, check):
    """The arrival, then the exits tried in order. check(A, B, tA, T) → verdict dict (dry_check.dry_check)."""
    b_start = describe_b_start(B)
    T, arrival_rule = arrival_in_b(b_start)
    # first pass: try the exits in the order of the rules, stop at the first clean guide
    cands, n_cands = ranked_exits(A, with_bridge_end=True)
    trials = []
    for d in cands:
        trials.append(trial(A, B, d, T, check))
        if trials[-1]["feasible"] and trials[-1]["clean_guide"]:
            break
    clean = [e for e in trials if e["feasible"] and e["clean_guide"]]
    # fewer than 2 clean guides: go on with phrase-end exits not tried yet (at most 8), until 2 are clean
    if len(clean) < MAX_CLEAN:
        tried = {round(e["exit_s"], 3) for e in trials}
        more, _ = ranked_exits(A, with_bridge_end=False)
        for d in [d for d in more if round(float(d["exit_s"]), 3) not in tried][:MORE_AFTER_FIRST]:
            trials.append(trial(A, B, d, T, check))
            if trials[-1]["feasible"] and trials[-1]["clean_guide"]:
                clean.append(trials[-1])
                if len(clean) >= MAX_CLEAN:
                    break
    # the exits kept for generation
    feasible = sorted([e for e in trials if e["feasible"]], key=lambda e: not e["clean_guide"])[
        :EXITS_FOR_GENERATION
    ]
    return dict(
        b_start=b_start,
        arrival_s=T,
        arrival_rule=arrival_rule,
        words_of_b_cut_at_arrival=[w[2] for w in words_at(B.words, T)],
        candidates_after_filters=n_cands,
        trials=trials,
        clean_found=len(clean),
        kept=feasible,
        least_bad=None if clean else least_bad(trials),
    )


def public(v):
    """Drop the internal fields of a verdict before writing it."""
    return {k: v_ for k, v_ in v.items() if not k.startswith("_")}


def choice_document(A, B, r, tier=None):
    """The choice.json document (CONVENTIONS.md): a, b, exit_s, arrival_s, rules, checks, plus the exits kept and every candidate tried."""
    kept = [public(e) for e in r["kept"]]
    return dict(
        a=A.id,
        b=B.id,
        exit_s=kept[0]["exit_s"] if kept else None,
        arrival_s=r["arrival_s"],
        feasible=bool(kept),
        exits=kept,
        rules=RULES,
        checks=dict(
            pair=tier,
            b_start=r["b_start"],
            arrival_rule=r["arrival_rule"],
            words_of_b_cut_at_arrival=r["words_of_b_cut_at_arrival"],
            lyrics_a=A.words is not None,
            lyrics_b=B.words is not None,
            replayed_passages_a=A.replayed is not None,
            candidates_after_filters=r["candidates_after_filters"],
            exits_tried=len(r["trials"]),
            exits_feasible=sum(e["feasible"] for e in r["trials"]),
            clean_guides=r["clean_found"],
            least_bad=public(r["least_bad"]) if r["least_bad"] else None,
            first_exit=(kept[0] if kept else None),
        ),
        candidates=[public(e) for e in r["trials"]],
    )


def card_of(song, cache_dir):
    """Tempo and 12-note profile of a song, cached (the CQT takes a few tens of seconds per song)."""
    f = Path(cache_dir) / f"{song.id}_note_profile.json"
    if f.exists():
        c = json.load(open(f))
        return dict(bpm=c["bpm"], profile=np.array(c["profile"]))
    c = song_card(song.beats, per_beat_chroma(song))
    f.parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(bpm=c["bpm"], profile=c["profile"].tolist()), open(f, "w"))
    return c


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--songs", default=str(ROOT / "work/songs"), help="folder of song folders (00_data)"
    )
    p.add_argument("--out", default=str(ROOT / "work/pairs"), help="folder of pair folders")
    p.add_argument("--pair", action="append", default=[], help="A-B (song ids), may be repeated")
    p.add_argument(
        "--rank-pairs",
        action="store_true",
        help="write the tier of every ordered pair of the songs to <out>/ready_pairs.json",
    )
    a = p.parse_args()
    from dry_check import dry_check

    songs = Path(a.songs)
    out = Path(a.out)
    cache = out / "_note_profiles"
    if a.rank_pairs:
        cards = {
            d.name: card_of(load_song(d), cache)
            for d in sorted(songs.iterdir())
            if (d / "song.json").exists()
        }
        out.mkdir(parents=True, exist_ok=True)
        json.dump(rank_pairs(cards), open(out / "ready_pairs.json", "w"), indent=1)
        print("→", out / "ready_pairs.json")
    status = 0
    for key in a.pair:
        ida, idb = key.split("-")
        A, B = load_song(songs / ida), load_song(songs / idb)
        r = choose_places(A, B, dry_check)
        doc = choice_document(A, B, r, pair_tier(card_of(A, cache), card_of(B, cache)))
        d = out / f"{ida}-{idb}"
        d.mkdir(parents=True, exist_ok=True)
        json.dump(doc, open(d / "choice.json", "w"), indent=1, ensure_ascii=False, default=float)
        print(
            f"{key}: exit {doc['exit_s']} → arrival {doc['arrival_s']} ({'feasible' if doc['feasible'] else 'INFEASIBLE'}) → {d / 'choice.json'}",
            flush=True,
        )
        status |= 0 if doc["feasible"] else 2
    return status


if __name__ == "__main__":
    sys.exit(main())
