"""Analysis of the listening-study answers (hypotheses H1-H3 and the before/after reading).

Only the rows of the analysed version count. Ours on each page is the family "final" (README, "The systems").
  H1: Ours - X > 0. Per external listener, mean over the pages; one-sided Wilcoxon and sign test, then per page.
  H2: Ours - G > 0.
  H3: F2 - X > 0 (pages 1 to 3) or S - X > 0 (page 3), Holm correction over these two.
  Before / after: "after" = Ours, "before" = F2 and S on page 3, each minus the X of its pair.
Also: means per page and family, the repeated excerpt, Kendall's W per page, each listener's Spearman against the others,
and the automatic measures against the external listeners' mean grade (--measures).
Listeners become L01, L02, ... (the two authors "author" and "second_author"); free-text comments are never read.

    python analyse_answers.py <answers.csv or folder> --key <key.json> --out <results prefix> [--measures measures.json] [--version 3]
"""

import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

FINAL = {1: "S", 2: "F1", 3: "F1", 4: "F6", 5: "F6", 6: "F6"}
H3_FAMILIES = {"F2": [1, 2, 3], "S_2_december": [3]}
BEFORE_FAMILIES = ("F2", "S_2_december")
# role values written by the study site
AUTHOR_ROLES = {"author": "author", "kaan": "second_author"}
FLAG_GAP = 2  # repeated excerpt: a gap of 2 points or more is flagged
ALPHA = 0.05
# Reading key of the measure names, written under the measures table.
MEASURE_KEYS = (
    "Keys: `ab_` Audiobox (CE enjoyment, CU usefulness, PC complexity, PQ production quality); "
    "`J_` the judge (`entree` at the entry of the zone, `arrivee` at the arrival in B, "
    "`dedans` inside the zone, `moy` mean); `rugosite` roughness; `harmonicite` harmonicity; "
    "`phase_arrivee` phase error at the arrival; `tempo_cv` tempo stability; "
    "`pente_timbre` timbre slope; `saut_niveau` level jump; `creux` dip; "
    "`quintes` key distance on the circle of fifths; `fad_mert`, `kad_mert` FAD and KAD with MERT. "
    "Suffixes: `E` whole excerpt, `Z` transition zone, `W8` 8 s around the arrival, "
    "`WA` 8 s around the start of the zone."
)


def load(source, key_path, version):
    files = sorted(glob.glob(os.path.join(source, "*.csv"))) if os.path.isdir(source) else [source]
    df = pd.concat(
        [pd.read_csv(f, dtype={"listener_id": str, "file": str}) for f in files], ignore_index=True
    )
    # K: key entry of each clip file
    K = {e["file"]: e for e in json.load(open(key_path))["excerpts"]}
    # Rows of another version are set aside and only counted.
    outside = df[~df["file"].isin(K)]
    if "study_version" in df:
        outside = pd.concat(
            [outside, df[df["file"].isin(K) & (df["study_version"].astype(str) != str(version))]]
        )
    note = dict(
        rows_outside_version=int(len(outside)),
        listeners_outside_version=int(outside["listener_id"].nunique()) if len(outside) else 0,
    )
    df = df.drop(outside.index)
    if not len(df):
        raise SystemExit(f"no row of version {version}")
    for c in ("group", "plan_group", "system", "before_after", "repeated", "repeated_of", "pair"):
        df["k_" + c] = df["file"].map(lambda f, c=c: K[f][c])
    if "group" in df and df["group"].notna().any():
        wrong = df[df["group"].notna() & (df["group"].astype(float) != df["k_group"].astype(float))]
        if len(wrong):
            print(f"WARNING: {len(wrong)} rows whose group does not match the key")
    df["rating"] = df["rating"].astype(float)
    # Analysis label: Ours on each page is "final"; S on page 3 is "S_2_december", the earlier 8,000-step version of ours.
    df["fam"] = [
        ("final" if s == FINAL[g] else ("S_2_december" if s == "S" else s))
        for s, g in zip(df["k_system"], df["k_plan_group"])
    ]
    return df, K, note


def anonymise(df):
    """listener_id -> L01, L02, ... (external, order of first appearance) or author / second_author."""
    names, n = {}, 0
    for lid, role in zip(df["listener_id"], df["listener_role"]):
        if lid in names:
            continue
        if role in AUTHOR_ROLES:
            names[lid] = (
                AUTHOR_ROLES[role]
                if AUTHOR_ROLES[role] not in names.values()
                else f"{AUTHOR_ROLES[role]}_{lid[-2:]}"
            )
        else:
            n += 1
            names[lid] = f"L{n:02d}"
    df = df.copy()
    df["listener_id"] = df["listener_id"].map(names)
    return df


def wilcoxon(x, alt="two-sided"):
    x = np.asarray([v for v in x if np.isfinite(v)])
    if len(x) == 0 or np.all(x == 0):
        return dict(
            n=int(len(x)),
            mean=float(np.mean(x)) if len(x) else None,
            median=float(np.median(x)) if len(x) else None,
            p_wilcoxon=None,
            p_sign=None,
        )
    w = stats.wilcoxon(x, alternative=alt, zero_method="wilcox")
    nz = x[x != 0]
    k = int((nz > 0).sum())
    s = stats.binomtest(k, len(nz), 0.5, alternative=alt).pvalue
    return dict(
        n=int(len(x)),
        mean=round(float(np.mean(x)), 3),
        median=round(float(np.median(x)), 3),
        positive=k,
        negative=int((nz < 0).sum()),
        zero=int((x == 0).sum()),
        p_wilcoxon=round(float(w.pvalue), 4),
        p_sign=round(float(s), 4),
    )


def holm(ps):
    """{name: p} -> {name: Holm-adjusted p}"""
    items = sorted(((p if p is not None else 1.0), k) for k, p in ps.items())
    m, out, cur = len(items), {}, 0.0
    for i, (p, k) in enumerate(items):
        cur = max(cur, min(1.0, (m - i) * p))
        out[k] = round(cur, 4)
    return out


def kendall_w(M):
    M = M[~np.isnan(M).any(1)]
    m, n = M.shape
    if m < 2 or n < 2:
        return None
    Rk = np.vstack([stats.rankdata(r) for r in M])
    S = ((Rk.sum(0) - m * (n + 1) / 2) ** 2).sum()
    T = sum(
        ((np.unique(r, return_counts=True)[1] ** 3 - np.unique(r, return_counts=True)[1]).sum())
        for r in M
    )
    return round(float(12 * S / (m**2 * (n**3 - n) - m * T)), 3)


def repeated_excerpt(df):
    out = []
    for (lid, role), g in df.groupby(["listener_id", "listener_role"]):
        for _, r in g[g["k_repeated"] == True].iterrows():  # noqa
            o = g[g["file"] == r["k_repeated_of"]]
            if len(o):
                d = abs(float(o["rating"].iloc[0]) - float(r["rating"]))
                out.append(
                    dict(
                        listener=lid,
                        role=AUTHOR_ROLES.get(role, role),
                        gap=d,
                        flagged=bool(d >= FLAG_GAP),
                    )
                )
    return sorted(out, key=lambda x: x["listener"])


def hypotheses(R, col, groups):
    # H1 and H2
    d1 = pd.DataFrame({g: col(g, "final") - col(g, "X") for g in groups})
    h1 = wilcoxon(d1.mean(axis=1), "greater")
    h1["per_group"] = {g: wilcoxon(d1[g], "greater") for g in groups}
    d2 = pd.DataFrame(
        {g: col(g, "final") - col(g, "G") for g in groups if col(g, "G").notna().any()}
    )
    h2 = wilcoxon(d2.mean(axis=1), "greater")
    h2["per_group"] = {g: wilcoxon(d2[g], "greater") for g in d2}
    # H3
    h3 = {}
    for f, gs in H3_FAMILIES.items():
        d = pd.DataFrame({g: col(g, f) - col(g, "X") for g in gs})
        h3[f] = wilcoxon(d.mean(axis=1), "greater")
        h3[f]["per_group"] = {g: wilcoxon(d[g], "greater") for g in gs}
    adj = holm({f: h3[f]["p_wilcoxon"] for f in h3})
    for f in h3:
        h3[f]["p_wilcoxon_holm"] = adj[f]
    R["H1_final_minus_X"], R["H2_final_minus_G"], R["H3_other_families_minus_X"] = h1, h2, h3
    R["H3_supported"] = bool(any(adj[f] < ALPHA and (h3[f]["median"] or 0) > 0 for f in h3))
    R["H1_supported"] = bool((h1["p_wilcoxon"] or 1) < ALPHA and (h1["median"] or 0) > 0)
    R["H2_supported"] = bool((h2["p_wilcoxon"] or 1) < ALPHA and (h2["median"] or 0) > 0)


def before_after(R, col, groups):
    after = {g: col(g, "final") - col(g, "X") for g in groups}
    before = {
        g: pd.concat(
            [col(g, f) - col(g, "X") for f in BEFORE_FAMILIES if col(g, f).notna().any()], axis=1
        ).mean(axis=1)
        for g in groups
        if any(col(g, f).notna().any() for f in BEFORE_FAMILIES)
    }
    common = [g for g in before if after[g].notna().any()]
    dd = pd.DataFrame({g: after[g] - before[g] for g in common}).mean(axis=1)
    R["after_minus_before_relative_to_X"] = dict(
        groups=common,
        after_minus_before=wilcoxon(dd),
        after_minus_X=wilcoxon(pd.DataFrame(after).mean(axis=1)),
        before_minus_X=wilcoxon(pd.DataFrame(before).mean(axis=1)),
        per_group={
            g: dict(
                after_minus_X=wilcoxon(after[g]),
                before_minus_X=wilcoxon(before[g]),
                gap=wilcoxon(after[g] - before[g]),
            )
            for g in common
        },
    )


def agreement(R, ext, K, groups):
    """Kendall's W per page and each listener's Spearman against the mean of the others, written into R (the results dict).
    ext: the rows of the external listeners; K: key entry of each clip file; groups: the pages."""
    R["kendall_W_per_group"] = {
        g: kendall_w(
            ext[ext["k_plan_group"] == g]
            .pivot_table(index="listener_id", columns="fam", values="rating")
            .values
        )
        for g in groups
    }
    loo = {}
    for lid, g in ext.groupby("listener_id"):
        others = ext[ext["listener_id"] != lid].groupby("file")["rating"].mean()
        s = g.set_index("file")["rating"]
        c = s.index.intersection(others.index)
        loo[lid] = round(float(stats.spearmanr(s[c], others[c])[0]), 3) if len(c) > 2 else None
    R["spearman_listener_vs_others"] = loo


def measures_vs_grades(R, ext, K, measures):
    """Spearman of each measure with the external listeners' mean grade, over all excerpts and centred within a page."""
    m_ext = ext.groupby("file")["rating"].mean()
    Mv = pd.DataFrame(measures).T
    Mv = Mv.loc[Mv.index.intersection(m_ext.index)]
    grp = pd.Series({f: K[f]["plan_group"] for f in Mv.index})
    grade = m_ext.loc[Mv.index]
    centred = grade - grade.groupby(grp).transform("mean")
    all_, within = {}, {}
    for c in Mv.columns:
        v = pd.to_numeric(Mv[c], errors="coerce")
        ok = v.notna()
        if ok.sum() < 5:
            continue
        all_[c] = round(float(stats.spearmanr(v[ok], grade[ok])[0]), 3)
        vc = v - v.groupby(grp).transform("mean")
        within[c] = round(float(stats.spearmanr(vc[ok], centred[ok])[0]), 3)
    R["measures_spearman_all"], R["measures_spearman_within_group"] = all_, within


def analyse(df, K, note, version, measures=None):
    """Every table of the results. df: the rows of the analysed version; K: key entry of each clip file; note: the counts
    of rows set aside; measures: {file: {measure: value}} or None. Returns (results dict, mean grade per page and family)."""
    R = dict(version=version, **note)
    R["repeated_excerpt"] = repeated_excerpt(df)
    base = df[df["k_repeated"] != True]  # noqa
    ext = base[base["listener_role"] == "external"]
    aut = base[base["listener_role"] != "external"]
    piv = ext.pivot_table(
        index="listener_id", columns=["k_plan_group", "fam"], values="rating", aggfunc="mean"
    )

    def col(g, s):
        return piv[(g, s)] if (g, s) in piv.columns else pd.Series(np.nan, index=piv.index)

    groups = sorted({int(K[f]["plan_group"]) for f in K})
    hypotheses(R, col, groups)
    before_after(R, col, groups)
    means = ext.groupby(["k_plan_group", "fam"])["rating"].mean().unstack()
    R["means_per_group_and_family_external"] = means.round(3).to_dict(orient="index")
    R["pairs"] = {int(g): K[next(f for f in K if K[f]["plan_group"] == g)]["pair"] for g in groups}
    agreement(R, ext, K, groups)
    R["authors"] = {
        lid: dict(
            role=AUTHOR_ROLES.get(role, role),
            means=g.groupby(["k_plan_group", "fam"])["rating"]
            .mean()
            .round(2)
            .unstack()
            .to_dict(orient="index"),
        )
        for (lid, role), g in aut.groupby(["listener_id", "listener_role"])
    }
    if measures:
        measures_vs_grades(R, ext, K, measures)
    R["n_external_listeners"] = int(ext["listener_id"].nunique())
    R["n_authors"] = int(aut["listener_id"].nunique())
    return R, means


def pages_phrase(pages):
    """[1] -> "page 1", [2, 3] -> "pages 2 and 3", [4, 5, 6] -> "pages 4 to 6"."""
    if len(pages) == 1:
        return f"page {pages[0]}"
    if len(pages) == 2:
        return f"pages {pages[0]} and {pages[1]}"
    if pages == list(range(pages[0], pages[-1] + 1)):
        return f"pages {pages[0]} to {pages[-1]}"
    return "pages " + ", ".join(str(g) for g in pages)


def ours_sentence(groups):
    """Which system is Ours (family "final") on each analysed page, read from FINAL."""
    by_system = {}
    for g in sorted(groups):
        by_system.setdefault(FINAL[g], []).append(g)
    parts = ", ".join(f"{s} on {pages_phrase(p)}" for s, p in by_system.items())
    return (
        "Page = group of the study plan (`group` in `grades.csv`). "
        f"Ours = family `final`: {parts}."
    )


def repeated_sentence(rows):
    """One sentence on the repeated excerpt, read from the largest gap."""
    if not rows:
        return "Repeated excerpt: no listener graded it twice."
    gaps = " or ".join(f"{g:g}" for g in sorted({r["gap"] for r in rows}))
    if not any(r["flagged"] for r in rows):
        return (
            f"Repeated excerpt: no listener changed its grade by {FLAG_GAP} points or more "
            f"(gaps of {gaps})."
        )
    flagged = ", ".join(f"{r['listener']} ({r['gap']:g})" for r in rows if r["flagged"])
    return f"Repeated excerpt: gap of {FLAG_GAP} points or more for {flagged}."


def markdown(R, means, version):
    def line(k, v):
        return f"| {k} | {v['n']} | {v['mean']} | {v['median']} | {v.get('positive')} / {v.get('negative')} / {v.get('zero')} | {v['p_wilcoxon']} | {v['p_sign']} |"

    T = [
        "| Reading | n | mean | median | + / − / = | p Wilcoxon | p sign |",
        "|---|---|---|---|---|---|---|",
    ]
    h1, h2, h3, ba = (
        R["H1_final_minus_X"],
        R["H2_final_minus_G"],
        R["H3_other_families_minus_X"],
        R["after_minus_before_relative_to_X"],
    )
    md = (
        [
            f"# Listening study, version {version}: results",
            "",
            f"External listeners: {R['n_external_listeners']}; authors (apart): {R['n_authors']}. Rows outside version {version} set aside: "
            f"{R['rows_outside_version']} ({R['listeners_outside_version']} listeners).",
            "",
            ours_sentence(R["pairs"]),
            "",
            "## H1: Ours minus X (per listener, mean over the pages; one-sided)",
            "",
        ]
        + T
        + [line("all pages", h1)]
    )
    md += [line(f"page {g} ({R['pairs'][g]})", v) for g, v in h1["per_group"].items()]
    md += (
        [
            "",
            f"H1 {'supported' if R['H1_supported'] else 'not supported'}.",
            "",
            "## H2: Ours minus G",
            "",
        ]
        + T
        + [line("all pages", h2)]
    )
    md += [line(f"page {g}", v) for g, v in h2["per_group"].items()]
    md += [
        "",
        f"H2 {'supported' if R['H2_supported'] else 'not supported'}.",
        "",
        "## H3: other families minus X (Holm)",
        "",
    ] + T
    md += [line(f"{f} (Holm p {v['p_wilcoxon_holm']})", v) for f, v in h3.items()]
    md += [
        "",
        f"H3 {'supported' if R['H3_supported'] else 'not supported'}.",
        "",
        "## After minus before, each relative to the X of its pair",
        "",
    ] + T
    md += [
        line(f"after − before (pages {ba['groups']})", ba["after_minus_before"]),
        line("after − X (all)", ba["after_minus_X"]),
        line("before − X (all)", ba["before_minus_X"]),
    ]
    md += [
        "",
        "## Means of the external listeners (page × family)",
        "",
        "| Page | " + " | ".join(means.columns) + " |",
        "|---|" + "---|" * len(means.columns),
    ]
    for g, r in means.iterrows():
        md.append(
            f"| {g} | " + " | ".join("" if pd.isna(x) else f"{x:.2f}" for x in r.values) + " |"
        )
    md += [
        "",
        f"Kendall's W per page: {R['kendall_W_per_group']}.",
        repeated_sentence(R["repeated_excerpt"]),
        "",
        "The authors' grades are in the JSON, apart.",
    ]
    if R.get("measures_spearman_all"):
        md += [
            "",
            "## Measures against the external listeners' mean grade (Spearman)",
            "",
            "| Measure | all | within a page |",
            "|---|---|---|",
        ]
        md += [
            f"| {c} | {R['measures_spearman_all'][c]} | {R['measures_spearman_within_group'][c]} |"
            for c in R["measures_spearman_all"]
        ]
        md += ["", MEASURE_KEYS]
    return "\n".join(md) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("answers", help="answers CSV exported from the site, or a folder of CSVs")
    p.add_argument("--key", required=True, help="key.json of the analysed version (kept private)")
    p.add_argument("--out", required=True, help="output prefix: <out>.json and <out>.md")
    p.add_argument(
        "--measures", default=None, help="optional {file: {measure: value}} from merge_measures.py"
    )
    p.add_argument("--version", type=int, default=3)
    a = p.parse_args()
    df, K, note = load(a.answers, a.key, a.version)
    df = anonymise(df)
    measures = json.load(open(a.measures)) if a.measures and os.path.exists(a.measures) else None
    R, means = analyse(df, K, note, a.version, measures)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(R, open(f"{a.out}.json", "w"), indent=1, ensure_ascii=False, default=float)
    md = markdown(R, means, a.version)
    Path(f"{a.out}.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
