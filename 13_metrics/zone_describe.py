"""Describe and situate: the standard measures of generated music, per system, on the generated zone alone,
and the same measures on the control half of the real passages ("witness" in items.json; see zone_embed.py).

  FAD, KAD (MERT, CLAP)  Frechet and kernel distances to the "reference" half of the real passages;
  Audiobox PQ            production quality, mean and standard deviation over the zones;
  key agreement          share of zones whose key is the key (or relative) of song A, of song B, of either; and within one fifth;
  tempo agreement        share of zones whose tempo is within 10 % of song A, of song B, of either (half and double accepted).
Every distance uses the same number of points per system (repeated draws, a fixed seed): the Frechet distance grows with fewer points.
Describe: one reference for all systems. Situate: each system against the real music of its own songs, next to the control half of
the same songs (the floor a system can reach). A third table keeps only the pairs that every system was rendered on.

    python zone_describe.py --work <folder of zone_embed.py> --out <folder> [--known-pq <measure file> ...]
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import zone_embed as E  # noqa
from handmade_measures import fifths_distance  # noqa

# ---- settings
SYSTEMS = ["G", "P", "S", "F1", "F6"]
NAMES = dict(
    G="INP (pretrained model alone)",
    P="PM (pair model alone)",
    S="full system (early version)",
    F1="full system (with a pair model)",
    F6="full system (without a pair model)",
    real="real music (control half)",
)
DRAWS, SEED = 10, 109
# points per draw at most; lowered to the size of the smallest group when it has fewer
POINTS = dict(mert=3000, clap=700)
# matched reference (same songs): the control half of 4 songs has about 290 CLAP slices
POINTS_MATCHED = dict(mert=3000, clap=250)
KAD_REFERENCE_POINTS = 3000
KAD_DRAW_MAX = 2000  # points of a draw used by the kernel distance
# the kernel width is the median distance among the first 1,500 reference points drawn
WIDTH_POINTS = 1500
KAD_SCALE = 1000
TEMPO_TOLERANCE = 0.10


# ---- distances
def sq_dist(a, b):
    return np.maximum((a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2 * a @ b.T, 0.0)


class Reference:
    """Gaussian of the reference points (for the Frechet distance) and a draw of them (for the kernel distance)."""

    def __init__(self, Y, rng):
        Y = Y.astype(np.float64)
        self.mu = Y.mean(0)
        sigma = np.cov(Y, rowvar=False)
        w, v = np.linalg.eigh(sigma)
        self.root = (v * np.sqrt(np.clip(w, 0, None))) @ v.T
        self.trace = float(np.trace(sigma))
        self.n = len(Y)
        self.Yk = Y[rng.choice(len(Y), size=min(KAD_REFERENCE_POINTS, len(Y)), replace=False)]
        d = sq_dist(self.Yk[:WIDTH_POINTS], self.Yk[:WIDTH_POINTS])
        self.h2 = float(np.median(d[np.triu_indices(len(d), 1)]))
        k = np.exp(-sq_dist(self.Yk, self.Yk) / (2 * self.h2))
        self.kyy = (k.sum() - np.trace(k)) / (len(k) * (len(k) - 1))

    def fad(self, X):
        """|mu - mu_r|^2 + Tr(S) + Tr(S_r) - 2 Tr((S S_r)^1/2), the last trace by the eigenvalues of S_r^1/2 S S_r^1/2."""
        X = X.astype(np.float64)
        d = X.mean(0) - self.mu
        sigma = np.cov(X, rowvar=False)
        lam = np.linalg.eigvalsh(self.root @ sigma @ self.root)
        return float(
            d @ d + np.trace(sigma) + self.trace - 2 * np.sqrt(np.clip(lam, 0, None)).sum()
        )

    def kad(self, X):
        X = X.astype(np.float64)
        m = len(X)
        kxx = np.exp(-sq_dist(X, X) / (2 * self.h2))
        kxy = np.exp(-sq_dist(X, self.Yk) / (2 * self.h2))
        return KAD_SCALE * float(
            (kxx.sum() - np.trace(kxx)) / (m * (m - 1)) + self.kyy - 2 * kxy.mean()
        )


def distances(X, reference, n, rng):
    """FAD and KAD with n points per draw: mean and standard deviation over the draws; None when the group has fewer than n points."""
    if len(X) < n:
        return None
    fad, kad = [], []
    for _ in range(DRAWS):
        x = X[rng.choice(len(X), size=n, replace=False)]
        fad.append(reference.fad(x))
        kad.append(reference.kad(x[: min(n, KAD_DRAW_MAX)]))
    return dict(
        fad=float(np.mean(fad)),
        fad_sd=float(np.std(fad)),
        kad=float(np.mean(kad)),
        kad_sd=float(np.std(kad)),
        points=int(len(X)),
    )


def stack(work, items, what):
    X = [
        np.load(E.embedding_file(work, i, what)).astype(np.float32)
        for i in items
        if E.embedding_file(work, i, what).exists()
    ]
    return np.concatenate(X) if X else np.zeros((0, 1), np.float32)


# ---- key, tempo, PQ
def tempo_gap(t1, t2):
    if not t1 or not t2:
        return None
    return min(abs(t1 * k / t2 - 1) for k in (0.5, 1.0, 2.0))


def agreements(item, local):
    """Agreement of a render with A and B (of a real passage with its own song): 1 / 0 per question, absent when not measurable."""
    zone = local["items"].get(item["id"])
    if not zone:
        return {}
    songs = (
        dict(A=local["songs"][item["song_a"]], B=local["songs"][item["song_b"]])
        if item["kind"] == "render"
        else dict(A=local["songs"][item["song"]])
    )
    r, fifths = {}, []
    for name, song in songs.items():
        if zone["key"] and song["key"]:
            fifths.append(fifths_distance((zone["key"], zone["mode"]), (song["key"], song["mode"])))
            r[f"key_{name}"] = int(fifths[-1] == 0)
        gap = tempo_gap(zone["tempo"], song["tempo"])
        if gap is not None:
            r[f"tempo_{name}"] = int(gap <= TEMPO_TOLERANCE)
    for what in ("key", "tempo"):
        if item["kind"] == "render" and f"{what}_A" in r and f"{what}_B" in r:
            r[f"{what}_A_or_B"] = int(r[f"{what}_A"] or r[f"{what}_B"])
        if item["kind"] == "real" and f"{what}_A" in r:
            r[f"{what}_A_or_B"] = r[f"{what}_A"]
    if len(fifths) == len(songs):  # a neighbour key (one step on the circle of fifths) of A or of B
        r["key_near"] = int(min(fifths) <= 1)
    return r


def production_quality(work, known_files):
    pq = E.known_pq(known_files)
    path = Path(work) / "audiobox.json"
    if path.exists():
        pq.update({cid: v["ab_PQ"] for cid, v in json.load(open(path))["values"].items()})
    return pq


# ---- the tables
def system_row(name, group, work, local, pq, references, points, rng):
    """Describe: one system against the common reference."""
    agree = [agreements(i, local) for i in group]
    share = lambda k: (
        float(np.mean([a[k] for a in agree if k in a])) if any(k in a for a in agree) else None
    )  # noqa
    q = [pq[i["id"]] for i in group if i["id"] in pq]
    row = dict(
        system=name,
        name=NAMES[name],
        renders=len(group),
        pairs=len({i.get("pair") or i["song"] for i in group}),
        audiobox_pq_mean=float(np.mean(q)) if q else None,
        audiobox_pq_sd=float(np.std(q)) if q else None,
        key_agrees_A_or_B=share("key_A_or_B"),
        key_agrees_A=share("key_A"),
        key_agrees_B=share("key_B"),
        key_within_one_fifth_A_or_B=share("key_near"),
        tempo_agrees_A_or_B=share("tempo_A_or_B"),
        tempo_agrees_A=share("tempo_A"),
        tempo_agrees_B=share("tempo_B"),
    )
    for what, n in points.items():
        d = distances(stack(work, group, what), references[what], n, rng)
        if d:
            row.update(
                {
                    f"fad_{what}": d["fad"],
                    f"fad_{what}_sd": d["fad_sd"],
                    f"kad_{what}": d["kad"],
                    f"kad_{what}_sd": d["kad_sd"],
                }
            )
    return row


def matched_row(group, work, reference_items, witness_items, rng):
    """Situate: the system against the real music of its own songs, next to the control half of the same songs."""
    songs = {s for i in group for s in (i["song_a"], i["song_b"])}
    reference = [i for i in reference_items if i["song"] in songs]
    witness = [i for i in witness_items if i["song"] in songs]
    row = dict(songs=len(songs))
    for what, n in POINTS_MATCHED.items():
        X_system, X_witness = stack(work, group, what), stack(work, witness, what)
        n = min(n, len(X_system), len(X_witness))
        ref = Reference(stack(work, reference, what), rng)
        d, w = distances(X_system, ref, n, rng), distances(X_witness, ref, n, rng)
        if d and w:
            row.update(
                {
                    f"fad_{what}_system": d["fad"],
                    f"fad_{what}_real": w["fad"],
                    f"fad_{what}_ratio": d["fad"] / w["fad"] if w["fad"] > 0 else None,
                    f"kad_{what}_system": d["kad"],
                    f"kad_{what}_real": w["kad"],
                }
            )
    return row


def same_pair_rows(groups, reference_items, work, local, pq, rng):
    """The systems were not rendered on the same pairs. For each pair every system has: the five systems and the control passages
    of its two songs, against the real music of those two songs, with the same number of points."""
    rows = []
    for pair in sorted(set.intersection(*[{i["pair"] for i in groups[s]} for s in SYSTEMS])):
        songs = set(pair.split("-", 1))
        in_pair = {s: [i for i in groups[s] if i["pair"] == pair] for s in SYSTEMS}
        in_pair["real"] = [i for i in groups["real"] if i["song"] in songs]
        references = {
            what: Reference(
                stack(work, [i for i in reference_items if i["song"] in songs], what), rng
            )
            for what in ("mert", "clap")
        }
        points = {
            what: min([n] + [len(stack(work, g, what)) for g in in_pair.values()])
            for what, n in POINTS.items()
        }
        for name, group in in_pair.items():
            agree = [agreements(i, local) for i in group]
            share = lambda k: (
                float(np.mean([a[k] for a in agree if k in a]))
                if any(k in a for a in agree)
                else None
            )  # noqa
            q = [pq[i["id"]] for i in group if i["id"] in pq]
            row = dict(
                pair=pair,
                system=name,
                renders=len(group),
                audiobox_pq_mean=float(np.mean(q)) if q else None,
                key_agrees_A_or_B=share("key_A_or_B"),
                key_within_one_fifth_A_or_B=share("key_near"),
            )
            for what in ("mert", "clap"):
                d = distances(stack(work, group, what), references[what], points[what], rng)
                if d:
                    row.update({f"fad_{what}": d["fad"], f"kad_{what}": d["kad"]})
            rows.append(row)
    return rows


def build(work, known_pq_files):
    data = E.load_items(work)
    items = data["items"]
    local = json.load(open(Path(work) / "keys_tempo.json"))
    pq = production_quality(work, known_pq_files)
    rng = np.random.default_rng(SEED)
    groups = {s: [i for i in items if i["kind"] == "render" and i["system"] == s] for s in SYSTEMS}
    reference_items = [i for i in items if i["kind"] == "real" and i["half"] == "reference"]
    groups["real"] = [i for i in items if i["kind"] == "real" and i["half"] == "witness"]
    references = {
        what: Reference(stack(work, reference_items, what), rng) for what in ("mert", "clap")
    }
    # the same number of points for every group: the wanted ceiling, or the size of the smallest group
    points = {
        what: min([n] + [len(stack(work, g, what)) for g in groups.values()])
        for what, n in POINTS.items()
    }
    describe, situate = [], []
    for name, group in groups.items():
        row = system_row(name, group, work, local, pq, references, points, rng)
        describe.append(row)
        if name != "real":
            situate.append(
                dict(system=name, **matched_row(group, work, reference_items, groups["real"], rng))
            )
    same_pair = same_pair_rows(groups, reference_items, work, local, pq, rng)
    real = describe[-1]
    for row, s in zip(describe, situate):  # distance of each system to real music on Audiobox PQ
        if row["audiobox_pq_mean"] is not None and real["audiobox_pq_mean"] is not None:
            s["pq_minus_real"] = row["audiobox_pq_mean"] - real["audiobox_pq_mean"]
            s["pq_minus_real_in_real_sd"] = s["pq_minus_real"] / real["audiobox_pq_sd"]
    meta = dict(
        passage_s=data["passage_s"],
        songs=len(data["songs"]),
        reference_passages=len(reference_items),
        witness_passages=len(groups["real"]),
        reference_points={what: references[what].n for what in references},
        draws=DRAWS,
        points_per_draw=points,
    )
    return describe, situate, same_pair, meta


DESCRIBE_COLUMNS = [
    "system",
    "name",
    "renders",
    "pairs",
    "fad_mert",
    "fad_mert_sd",
    "fad_clap",
    "fad_clap_sd",
    "kad_mert",
    "kad_clap",
    "audiobox_pq_mean",
    "audiobox_pq_sd",
    "key_agrees_A_or_B",
    "key_agrees_A",
    "key_agrees_B",
    "key_within_one_fifth_A_or_B",
    "tempo_agrees_A_or_B",
    "tempo_agrees_A",
    "tempo_agrees_B",
]
SAME_PAIR_COLUMNS = [
    "pair",
    "system",
    "renders",
    "fad_mert",
    "kad_mert",
    "kad_clap",
    "audiobox_pq_mean",
    "key_agrees_A_or_B",
    "key_within_one_fifth_A_or_B",
]
SITUATE_COLUMNS = [
    "system",
    "songs",
    "fad_mert_system",
    "fad_mert_real",
    "fad_mert_ratio",
    "fad_clap_system",
    "fad_clap_real",
    "fad_clap_ratio",
    "kad_mert_system",
    "kad_mert_real",
    "kad_clap_system",
    "kad_clap_real",
    "pq_minus_real",
    "pq_minus_real_in_real_sd",
]


def write_csv(rows, columns, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(columns)
        for r in rows:
            w.writerow(
                [
                    (
                        ""
                        if r.get(c) is None
                        else (round(r[c], 4) if isinstance(r[c], float) else r[c])
                    )
                    for c in columns
                ]
            )


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--work", required=True, help="folder written by zone_embed.py")
    p.add_argument(
        "--out",
        required=True,
        help="folder for zone_describe.csv, zone_situate.csv and zone_describe.json",
    )
    p.add_argument(
        "--known-pq", nargs="*", help="measure files that already hold ab_PQ_Z for the renders"
    )
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    describe, situate, same_pair, meta = build(a.work, a.known_pq)
    write_csv(describe, DESCRIBE_COLUMNS, out / "zone_describe.csv")
    write_csv(situate, SITUATE_COLUMNS, out / "zone_situate.csv")
    write_csv(same_pair, SAME_PAIR_COLUMNS, out / "zone_same_pair.csv")
    json.dump(
        dict(meta=meta, describe=describe, situate=situate, same_pair=same_pair),
        open(out / "zone_describe.json", "w"),
        indent=1,
    )
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
