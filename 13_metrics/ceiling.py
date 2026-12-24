"""The ceiling: how well can any measure follow the grades, given that the grades do not fully agree with themselves?

  - the first listener's self-agreement: first grade against second grade of the same file, over all clips and within a pair
    (grades centred on the pair mean, pairs with at least 3 clips);
  - the two listeners of the pilot blind test: first-listener mean against second-listener mean on its 12 clips.
Ceiling of a measure = sqrt(2r / (1 + r)): the reliability of the mean of two grades (Spearman-Brown), square-rooted.

    python ceiling.py --clips <graded clips CSV> --out ../results/13_metrics/ceiling.json
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa

MIN_CLIPS_PER_PAIR = 3  # pairs with fewer clips are left out of the within-pair reading
BLIND_SYSTEMS = "SPXG"


def grades(text):
    return [float(x) for x in text.split()] if text.strip() else []


def rho(a, b):
    r = spearmanr(a, b)
    return dict(rho=round(float(r.statistic), 3), p=float(f"{r.pvalue:.2g}"), n=len(a))


def ceiling(r):
    r = max(r, 0.0)
    return round(float(np.sqrt(2 * r / (1 + r))), 3)


def author_self_agreement(rows):
    """First against second grade, over all clips graded twice, and within a pair."""
    twice = [(r, grades(C._get(r, "author_grades"))) for r in rows]
    twice = [(r, g) for r, g in twice if len(g) >= 2]
    first = np.array([g[0] for _, g in twice])
    second = np.array([g[1] for _, g in twice])
    gaps = Counter(min(int(abs(a - b)), 2) for a, b in zip(first, second))
    # Within a pair: centre both listenings by the pair mean (both listenings together).
    by_pair = defaultdict(list)
    for r, g in twice:
        by_pair[C._get(r, "pair")].append((g[0], g[1]))
    c1, c2 = [], []
    for pair, values in by_pair.items():
        if not pair or sum(1 for r in rows if C._get(r, "pair") == pair) < MIN_CLIPS_PER_PAIR:
            continue
        a = np.array(values, float)
        m = a.mean()
        c1 += list(a[:, 0] - m)
        c2 += list(a[:, 1] - m)
    return dict(
        all=rho(first, second),
        pearson=round(float(pearsonr(first, second).statistic), 3),
        within_pair=rho(np.array(c1), np.array(c2)),
        gaps=dict(zero=gaps[0], one=gaps[1], two_or_more=gaps[2]),
        mean_first=round(float(first.mean()), 2),
        mean_second=round(float(second.mean()), 2),
    )


def two_listeners_blind(rows):
    """First-listener mean against second-listener mean on the pilot blind-test clips, and the mean of each system."""
    blind = [
        (
            np.mean(grades(C._get(r, "author_grades"))),
            np.mean(grades(C._get(r, "second_listener_grades"))),
            C._get(r, "blind_system"),
        )
        for r in rows
        if C._get(r, "blind_system")
        and grades(C._get(r, "author_grades"))
        and grades(C._get(r, "second_listener_grades"))
    ]
    per_system = {
        s: dict(
            author=round(float(np.mean([a for a, _, t in blind if t == s])), 2),
            second_listener=round(float(np.mean([b for _, b, t in blind if t == s])), 2),
        )
        for s in BLIND_SYSTEMS
    }
    return dict(
        spearman=rho([a for a, _, _ in blind], [b for _, b, _ in blind]), per_system=per_system
    )


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--clips", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    rows = C.read_rows(a.clips)
    me = author_self_agreement(rows)
    two = two_listeners_blind(rows)
    res = dict(
        method=__doc__.strip(),
        author_self_agreement=me,
        two_listeners_blind=two,
        ceiling_of_a_measure=dict(
            all=ceiling(me["all"]["rho"]),
            within_pair=ceiling(me["within_pair"]["rho"]),
            blind=ceiling(two["spearman"]["rho"]),
        ),
    )
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=1)
    print(json.dumps(res["ceiling_of_a_measure"]))


if __name__ == "__main__":
    main()
