"""The correlation table between every measure and the grades, with the verdict rules.

For each measure (one row per window):
  all        Spearman rho between measure and grade, over every clip that has a value;
  pair       rho between measure and grade both centred on the pair mean (clips with a value), pairs of at least 3 clips;
Every rho is also given "oriented" (times the expected direction: positive = in the expected direction).
Verdict: "useful" if oriented pair rho >= 0.4, the control holds (the pilot blind-test order S > P > X and G, oriented) and another oriented reading >= 0.4;
"lead" if pair rho >= 0.4 without the control; "reversed" if some oriented reading <= -0.4; otherwise "not useful".

    python correlations.py --clips <graded clips CSV> --measures <measure folder> --ceiling ceiling.json --out <folder>
"""

import argparse
import csv
import json
import sys
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa

THRESHOLD = 0.4  # main criterion: within-pair rho >= 0.4 in the expected direction
MIN_CLIPS_PER_PAIR = 3
MIN_VALUES = 4  # fewer values than this, or a constant column: no rho
# Expected direction: +1 = better grade when larger, -1 = when smaller.
DIRECTIONS = [
    (r"^clap_dist_", -1, "1a CLAP, distance to the reference"),
    (r"^kad_clap_", -1, "1b KAD CLAP"),
    (r"^clap_AZ$", +1, "1c CLAP, zone against A"),
    (r"^clap_ZB$", +1, "1c CLAP, zone against B"),
    (r"^kad_mert_", -1, "1d KAD MERT"),
    (r"^fad_mert_", -1, "1e FAD MERT"),
    (r"^ab_CE_", +1, "2 Audiobox CE (enjoyment)"),
    (r"^ab_CU_", +1, "2 Audiobox CU (usefulness)"),
    (r"^ab_PC_", +1, "2 Audiobox PC (complexity)"),
    (r"^ab_PQ_", +1, "2 Audiobox PQ (production quality)"),
    (r"^se_coherence_", +1, "3a SongEval coherence"),
    (r"^se_musicality_", +1, "3a SongEval musicality"),
    (r"^se_memorability_", +1, "3a SongEval memorability"),
    (r"^se_clarity_", +1, "3a SongEval clarity"),
    (r"^se_naturalness_", +1, "3a SongEval naturalness"),
    (r"^muqeval_MI_", +1, "3b MuQ-Eval"),
    (r"^tunejury_", +1, "4 TuneJury"),
    (r"^cocola_before_", +1, "5a COCOLA, before against start"),
    (r"^cocola_after_", +1, "5b COCOLA, end against after"),
    (r"^cocola_drums_(E|Z|W8)$", +1, "5c COCOLA, drums against the rest"),
    (r"^cocola_vocals_(E|Z|W8)$", +1, "5c COCOLA, vocals against the rest"),
    (r"^roughness_", -1, "6a Roughness"),
    (r"^harmonicity_", +1, "6b Harmonicity"),
    (r"^phase_at_arrival$", -1, "7a Phase error at the arrival"),
    (r"^tempo_cv_", -1, "7b Tempo stability (CV)"),
    (r"^J_", +1, "8a The precedence judge"),
    (r"^timbre_slope_", -1, "8b Timbre slope"),
    (r"^level_jump_", -1, "8c Level jump"),
    (r"^dip_", -1, "8d Dip"),
    (r"^fifths_", -1, "8e Key (circle of fifths)"),
]
JUDGE_WINDOWS = dict(J_entry="entry", J_arrival="arrival", J_inside_min="Z", J_inside_mean="Z")


def direction(key):
    for pattern, sign, name in DIRECTIONS:
        if re.search(pattern, key):
            return sign, name
    return None, None


def rho(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < MIN_VALUES or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None, None, len(a)
    r = spearmanr(a, b)
    return float(r.statistic), float(r.pvalue), len(a)


def within_pair(pairs_values):
    """measure and grade centred on their pair mean, pairs with at least 3 clips."""
    cm, cg = [], []
    for values in pairs_values.values():
        if len(values) < MIN_CLIPS_PER_PAIR:
            continue
        a = np.array(values, float)
        cm += list(a[:, 0] - a[:, 0].mean())
        cg += list(a[:, 1] - a[:, 1].mean())
    return rho(cm, cg)


def verdict(o_all, o_pair, o_blind, control):
    if (
        o_pair is not None
        and o_pair >= THRESHOLD
        and control
        and ((o_all or 0) >= THRESHOLD or (o_blind or 0) >= THRESHOLD)
    ):
        return "useful"
    if o_pair is not None and o_pair >= THRESHOLD:
        return "lead"
    bad = [
        n
        for n, r in (("all", o_all), ("pair", o_pair), ("blind", o_blind))
        if r is not None and r <= -THRESHOLD
    ]
    return f"reversed ({', '.join(bad)})" if bad else "not useful"


def window_of(key):
    if key in JUDGE_WINDOWS:
        return JUDGE_WINDOWS[key]
    last = key.rsplit("_", 1)[-1]
    return last if last in ("E", "Z", "W8", "WA") else "—"


def row_for(key, clips, values, source):
    sign, name = direction(key)
    have = [(c, values.get(c["id"], {}).get(key)) for c in clips]
    have = [(c, x) for c, x in have if x is not None and np.isfinite(x)]
    r_all, p_all, n_all = rho([x for _, x in have], [c["grade"] for c, _ in have])
    by_pair = defaultdict(list)
    for c, x in have:
        if c["pair"]:
            by_pair[c["pair"]].append((x, c["grade"]))
    r_pair, p_pair, n_pair = within_pair(by_pair)
    blind = [(c, x) for c, x in have if c["blind_system"]]
    r_blind, p_blind, n_blind = rho([x for _, x in blind], [c["grade"] for c, _ in blind])
    means = {
        s: float(np.mean([x for c, x in blind if c["blind_system"] == s]))
        for s in "SPXG"
        if any(c["blind_system"] == s for c, _ in blind)
    }
    # Control: the measure must order the pilot blind-test systems as the listeners did (S before P, P before X and G).
    control = len(means) == 4 and sign * means["S"] > sign * means["P"] > max(
        sign * means["X"], sign * means["G"]
    )
    o = lambda r: None if r is None else sign * r
    o_all, o_pair, o_blind = o(r_all), o(r_pair), o(r_blind)
    return dict(
        measure=name,
        key=key,
        window=window_of(key),
        expected_direction=sign,
        source=source[key],
        rho_all=r_all,
        p_all=p_all,
        n_all=n_all,
        rho_pair=r_pair,
        p_pair=p_pair,
        n_pair=n_pair,
        rho_blind=r_blind,
        p_blind=p_blind,
        n_blind=n_blind,
        oriented_all=o_all,
        oriented_pair=o_pair,
        oriented_blind=o_blind,
        S=means.get("S"),
        P=means.get("P"),
        X=means.get("X"),
        G=means.get("G"),
        control_order=control,
        verdict=verdict(o_all, o_pair, o_blind, control),
    )


def table(clips, values, source):
    names = [d[2] for d in DIRECTIONS]
    keys = sorted(
        {k for v in values.values() for k in v if direction(k)[0] is not None},
        key=lambda k: (names.index(direction(k)[1]), k),
    )
    rows = [row_for(k, clips, values, source) for k in keys]
    # no value at all: not applicable (COCOLA before/after on the whole clip)
    return [r for r in rows if r["n_all"] > 0]


def write_csv(rows, path):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})


def write_markdown(rows, ceiling, path):
    f2 = lambda v: "—" if v is None else f"{v:+.2f}"
    md = ["# Correlation table (Spearman rho, oriented: positive = in the expected direction)", ""]
    if ceiling:
        md += [
            f"Ceiling of a measure (step 1): all {ceiling['all']}, within a pair {ceiling['within_pair']}, pilot blind test {ceiling['blind']}. "
            f"Main criterion: {THRESHOLD} within a pair.",
            "",
        ]
    md += [
        "| Measure | Key | Window | Direction | All (n) | Within pair (n) | Pilot blind test (n) | Order S>P>X,G | Verdict |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        md.append(
            f"| {r['measure']} | `{r['key']}` | {r['window']} | {'+' if r['expected_direction'] > 0 else '−'} | "
            f"{f2(r['oriented_all'])} ({r['n_all']}) | {f2(r['oriented_pair'])} ({r['n_pair']}) | "
            f"{f2(r['oriented_blind'])} ({r['n_blind']}) | {'yes' if r['control_order'] else 'no'} | {r['verdict']} |"
        )
    Path(path).write_text("\n".join(md) + "\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--clips", required=True)
    p.add_argument("--measures", required=True, help="folder of measure files")
    p.add_argument(
        "--ceiling", default=None, help="ceiling.json from ceiling.py (for the Markdown header)"
    )
    p.add_argument(
        "--out", required=True, help="output folder: correlations.csv and correlations.md"
    )
    a = p.parse_args()
    clips = C.read_clips(a.clips)
    values, source = C.load_measures(a.measures)
    rows = table(clips, values, source)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(rows, out / "correlations.csv")
    ceiling = json.load(open(a.ceiling))["ceiling_of_a_measure"] if a.ceiling else None
    write_markdown(rows, ceiling, out / "correlations.md")
    print(len(rows), "rows;", dict(Counter(r["verdict"] for r in rows)))


if __name__ == "__main__":
    main()
