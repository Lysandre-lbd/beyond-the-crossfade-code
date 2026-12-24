"""The precedence judge (01_judge) against our ears, on every rated render of our listening pages (report section 4.2).
The three questions and their criteria are in this folder's README.

Measures of one render (zone = the zone shown on the page, s of the page's file):
  J_entree = J(zone start); J_arrivee = J(zone end);
  J_dedans = J(t) for t from start + 8 to end − 8 every 1 s (both windows inside the zone): mean and minimum;
  J_large = the same from start to end; timbre_max, saut_max_db = sound_curves.zone_summary.

Inputs:
  --inventory   the rated pages: per page, its clips (v, audio, md5, zone start and end, control flag) and its
                listenings (per clip: grade "note", marks "marques_s" in s from the zone start, mark types "types",
                and the "which do you prefer?" answers "preferences")
  --alignment   the output of crossfade_reference.py
  --codes       the judge's cached codes (judge_windows.py): <md5>.npz per render, <crossfade key>.npz per crossfade
  --curves      the cached timbre and level curves (sound_curves.py), <md5>.npz per render
  --weights     the judge's weights (01_judge)

    python judge_vs_ears.py --inventory rated_pages.json --alignment alignment.json --codes <dir> --curves <dir> --weights <judge checkpoint> --out judge_vs_ears.json
"""

import argparse
import itertools
import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sound_curves as SC  # noqa
from judge_windows import JunctionScorer, load_codes  # noqa

warnings.filterwarnings("ignore")

# ---- settings
# the rated pages are numbered by series ("E<n>" in the inventory); the analysis keeps series 66 and later
FIRST_EXPERIMENT = 66
BOOT_DRAWS = 2000
BOOT_SEED = 86
MARK_SNAP_S = 0.5  # a mark is matched to the nearest whole-second junction within 0.5 s
FREE_S = 2.0  # "elsewhere" = farther than this from any mark
ZONE_WIDEN_S = 2.0  # zone widened on each side for the marks (some fall on B's first beat)
CROSSFADE_BEFORE_S = 14.0  # the crossfade file starts 14 s before its zone
# sign: +1 = higher is predicted better
MEASURES = [
    ("J_dedans_min", 1),
    ("J_dedans_moy", 1),
    ("J_large_min", 1),
    ("J_large_moy", 1),
    ("J_entree", 1),
    ("J_arrivee", 1),
    ("timbre_max", -1),
    ("saut_max_db", -1),
]

RNG = np.random.default_rng(BOOT_SEED)


def experiment_number(name):
    return int(re.match(r"E(\d+)", name).group(1))


class Ratings:
    """The rated listenings, their renders, and every measure of each render."""

    def __init__(self, inventory, alignment, codes_dir, curves_dir, scorer, first=FIRST_EXPERIMENT):
        self.pages = [
            p for p in json.load(open(inventory)) if experiment_number(p["experience"]) >= first
        ]
        # pages whose audio was replaced after the grades are set aside
        self.dropped = [p["page"] for p in self.pages if p.get("page_reecrite_apres_export")]
        self.pages = [p for p in self.pages if not p.get("page_reecrite_apres_export")]
        self.align = (
            {r["md5"]: r for r in json.load(open(alignment))}
            if alignment and Path(alignment).exists()
            else {}
        )
        self.codes_dir, self.curves_dir, self.j = codes_dir, curves_dir, scorer
        self._m = {}
        self.without_audio = 0
        self.without_codes = []

    def crossfade_measures(self, cal):
        """The same junction measures on the plain crossfade of the same songs (zone from 14 s, same length)."""
        df = load_codes(self.codes_dir, cal["cle_fondu"])
        fs, fe = CROSSFADE_BEFORE_S, round(CROSSFADE_BEFORE_S + cal["Lz"], 3)
        gf = np.arange(fs, np.floor(fe) + 1e-6, 1.0)
        Jf = self.j.curve(df, gf)
        st = (gf >= fs + 8 - 1e-6) & (gf <= fe - 8 + 1e-6)
        return dict(
            F_entree=float(self.j.curve(df, [fs])[0]),
            F_arrivee=float(self.j.curve(df, [fe])[0]),
            F_dedans_moy=float(np.nanmean(Jf[st])) if st.sum() else np.nan,
            F_dedans_min=float(np.nanmin(Jf[st])) if st.sum() else np.nan,
        )

    def measures(self, c):
        """Every measure of one render of a page (dict c of the inventory), memoised by md5 and zone."""
        k = (c["md5"], c["debut_zone_s"], c["fin_zone_s"])
        if k in self._m:
            return self._m[k]
        d = load_codes(self.codes_dir, c["md5"])
        if d is None:
            self.without_codes.append(c["audio"])
            self._m[k] = None
            return None
        zs, ze = c["debut_zone_s"], c["fin_zone_s"]
        # whole-second junctions of the zone
        grid = np.arange(np.ceil(zs), np.floor(ze) + 1e-6, 1.0)
        Jg = self.j.curve(d, grid)
        inside = (grid >= zs + 8 - 1e-6) & (grid <= ze - 8 + 1e-6)
        out = dict(
            md5=c["md5"],
            zs=zs,
            ze=ze,
            duree=float(d["duree"]),
            grille=grid,
            J=Jg,
            J_entree=float(self.j.curve(d, [round(zs, 3)])[0]),
            J_arrivee=float(self.j.curve(d, [round(ze, 3)])[0]),
            J_dedans_moy=float(np.nanmean(Jg[inside])) if inside.sum() else np.nan,
            J_dedans_min=float(np.nanmin(Jg[inside])) if inside.sum() else np.nan,
            J_large_moy=float(np.nanmean(Jg)),
            J_large_min=float(np.nanmin(Jg)),
        )
        # for the marks: zone ± 2 s
        gm = np.arange(np.ceil(zs) - ZONE_WIDEN_S, np.floor(ze) + ZONE_WIDEN_S + 1e-6, 1.0)
        out.update(grille_m=gm, J_m=self.j.curve(d, gm))
        cm = SC.curves(c["audio"], c["md5"], self.curves_dir)
        out.update(SC.zone_summary(cm, zs, ze))
        out["_courbes"] = cm
        cal = self.align.get(c["md5"])
        if (
            cal
            and cal.get("cle_fondu")
            and load_codes(self.codes_dir, cal["cle_fondu"]) is not None
        ):
            out.update(self.crossfade_measures(cal))
        if cal:
            out.update(
                paire="-".join(cal["paire"]) if cal.get("paire") else None,
                tA=cal.get("tA"),
                tB=cal.get("tB"),
            )
        self._m[k] = out
        return out

    def listenings(self):
        """(page, listening, [(clip, answer, measures)]) for each listening; controls and renders without audio left out."""
        for p in self.pages:
            for e in p["ecoutes"]:
                rows = []
                for c in p["clips"]:
                    a = e["rendus"].get(c["v"])
                    if c.get("temoin") or a is None:
                        continue
                    if not c["audio"]:
                        self.without_audio += 1
                        continue
                    m = self.measures(c)
                    if m is not None:
                        rows.append((c, a, m))
                yield p, e, rows


def boot_ci(units, stat, draws=BOOT_DRAWS):
    """95 % interval by resampling the units (the listenings: pairs of renders of one page are not independent)."""
    v = []
    for _ in range(draws):
        s = [units[i] for i in RNG.integers(0, len(units), len(units))]
        try:
            v.append(stat(s))
        except Exception:
            pass
    v = np.array([x for x in v if np.isfinite(x)])
    return (
        [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
        if len(v)
        else [np.nan, np.nan]
    )


def preferred_pairs(e, rows):
    """(preferred, other, source) for one listening: the 'which do you prefer?' answers first, else different grades."""
    out, seen = [], set()
    present = {c["v"] for c, _, _ in rows}
    for pr in e["preferences"]:
        if pr["choix"] in (pr["x"], pr["y"]) and pr["x"] in present and pr["y"] in present:
            good, bad = (pr["x"], pr["y"]) if pr["choix"] == pr["x"] else (pr["y"], pr["x"])
            seen.add(frozenset((pr["x"], pr["y"])))
            out.append((good, bad, "préférence"))
    for (u, a, _), (v, b, _) in itertools.combinations([(c["v"], a, m) for c, a, m in rows], 2):
        if (
            frozenset((u, v)) in seen
            or a["note"] is None
            or b["note"] is None
            or a["note"] == b["note"]
        ):
            continue
        out.append((u, v, "note") if a["note"] > b["note"] else (v, u, "note"))
    return out


def agreement(N, key, sign=+1):
    """Does the measure (sign × value) agree with the listener's preference? Chance = 50 %."""
    clusters, detail = [], []
    for p, e, rows in N.listenings():
        by_v = {c["v"]: (c, a, m) for c, a, m in rows}
        res = []
        for good, bad, src in preferred_pairs(e, rows):
            xb, xm = sign * by_v[good][2][key], sign * by_v[bad][2][key]
            if (
                not (np.isfinite(xb) and np.isfinite(xm))
                or by_v[good][0]["md5"] == by_v[bad][0]["md5"]
                or xb == xm
            ):
                continue
            if not (
                np.isfinite(by_v[good][2]["J_dedans_min"])
                and np.isfinite(by_v[bad][2]["J_dedans_min"])
            ):
                continue  # same pairs for every measure
            res.append(float(xb > xm))
            detail.append(
                dict(
                    page=p["page"],
                    ecoute=Path(e["fichier"]).name,
                    prefere=good,
                    autre=bad,
                    source=src,
                    ok=bool(xb > xm),
                )
            )
        if res:
            clusters.append(res)
    flat = sum(clusters, [])
    if not flat:
        return dict(n_paires=0)
    k, n = int(sum(flat)), len(flat)
    return dict(
        n_paires=n,
        n_ecoutes=len(clusters),
        accord=k / n,
        ic95_grappes=boot_ci(clusters, lambda s: np.mean(sum(s, []))),
        ic95_wilson=[float(x) for x in stats.binomtest(k, n).proportion_ci(method="wilson")],
        p_binomial=float(stats.binomtest(k, n, 0.5).pvalue),
        n_preferences=sum(d["source"] == "préférence" for d in detail),
        detail=detail,
    )


def best_of_page(N, key, sign=+1):
    """Does the render with the single best grade of a listening also have the best score? Chance = mean of 1 / renders."""
    ok, chance = [], []
    for p, e, rows in N.listenings():
        rows = [x for x in rows if x[1]["note"] is not None and np.isfinite(x[2][key])]
        if len(rows) < 2:
            continue
        grades = [a["note"] for _, a, _ in rows]
        top = max(grades)
        if grades.count(top) > 1:
            continue
        best = [m for _, a, m in rows if a["note"] == top][0]
        ok.append(float(sign * best[key] == max(sign * m[key] for _, _, m in rows)))
        chance.append(1 / len(rows))
    return dict(
        n_ecoutes=len(ok),
        accord=float(np.mean(ok)) if ok else np.nan,
        hasard=float(np.mean(chance)) if ok else np.nan,
    )


def centred_spearman(N, key):
    """Spearman between the grade and the measure, both centred per listening; one point per file (mean of its appearances)."""
    by_file = {}
    for p, e, rows in N.listenings():
        rows = [x for x in rows if x[1]["note"] is not None and np.isfinite(x[2][key])]
        if len(rows) < 2:
            continue
        mn = np.mean([a["note"] for _, a, _ in rows])
        mj = np.mean([m[key] for _, _, m in rows])
        for c, a, m in rows:
            by_file.setdefault(c["md5"], []).append((a["note"] - mn, m[key] - mj))
    xs = np.array(
        [[np.mean([v[0] for v in L]), np.mean([v[1] for v in L])] for L in by_file.values()]
    )
    if len(xs) < 5:
        return dict(n_rendus=len(xs))
    rho = stats.spearmanr(xs[:, 0], xs[:, 1])
    return dict(
        n_rendus=len(xs),
        rho=float(rho.statistic),
        p=float(rho.pvalue),
        ic95=boot_ci(
            list(xs), lambda s: stats.spearmanr(np.array(s)[:, 0], np.array(s)[:, 1]).statistic
        ),
    )


def marks_auc(N):
    """AUC = P(J at a mark < J elsewhere in the same render), pooled over renders; timbre and level jump (high at a mark) at the same instants."""
    per_render = {}
    n_marks = 0
    n_marks_out = 0
    for p, e, rows in N.listenings():
        for c, a, m in rows:
            if not a["marques_s"]:
                continue
            g = m["grille_m"]
            J = m["J_m"]
            ok = np.isfinite(J)
            tm = [c["debut_zone_s"] + x for x in a["marques_s"]]
            idx = []
            for t in tm:
                i = int(np.argmin(np.abs(g - t))) if len(g) else -1
                if i >= 0 and abs(g[i] - t) <= MARK_SNAP_S and ok[i]:
                    idx.append(i)
                    n_marks += 1
                else:
                    n_marks_out += 1
            if not idx:
                continue
            free = [i for i in range(len(g)) if ok[i] and min(abs(g[i] - t) for t in tm) > FREE_S]
            if not free:
                continue
            cm = m["_courbes"]
            tim = np.array([SC.around(cm["tim"], t) for t in g])
            jump = np.array([SC.around(cm["saut"], t) for t in g])
            r = per_render.setdefault(c["md5"], dict(J=[0, 0], timbre=[0, 0], saut=[0, 0]))
            for i in idx:
                for j in free:
                    for name, x, s in (("J", J, -1), ("timbre", tim, 1), ("saut", jump, 1)):
                        if np.isfinite(x[i]) and np.isfinite(x[j]):
                            r[name][0] += (
                                1.0 if s * x[i] > s * x[j] else (0.5 if x[i] == x[j] else 0.0)
                            )
                            r[name][1] += 1
    out = dict(
        n_rendus=len(per_render),
        n_marques=n_marks,
        n_marques_hors_zone_ou_sans_jonction=n_marks_out,
    )
    U = list(per_render.values())
    for name in ("J", "timbre", "saut"):
        f = lambda s, name=name: sum(u[name][0] for u in s) / max(1, sum(u[name][1] for u in s))
        out[name] = dict(auc=f(U), ic95=boot_ci(U, f), paires=int(sum(u[name][1] for u in U)))
    return out


def _auc_counts(pos, neg):
    num = sum((x > neg).sum() + 0.5 * (x == neg).sum() for x in pos)
    return num, len(pos) * len(neg)


def marks_controls(N):
    """Controls of the marks AUC:
    a. position only: closeness to the zone end (B's first beat) and to the zone start;
    b. marks strictly inside the zone (more than 2 s from both edges);
    c. per mark type (0 none, 1 dry, 2 fade, 3 abrupt style, 4 arrival in B, 5 drop-out, 6 lyrics, 7 hook);
    d. among the skeleton events written in the page keys, are the marked ones lower in J?"""
    agg = {}
    ev = dict(J=[], timbre=[], lab=[])

    def add(group, name, pos, neg, render):
        a = agg.setdefault(group, {}).setdefault(name, {})
        r = a.setdefault(render, [0.0, 0])
        n, d = _auc_counts(np.asarray(pos), np.asarray(neg))
        r[0] += n
        r[1] += d

    for p, e, rows in N.listenings():
        key = json.load(open(p["cle"])) if p.get("cle") else {}
        for c, a, m in rows:
            g = m["grille_m"]
            J = m["J_m"]
            ok = np.isfinite(J)
            zs, ze = c["debut_zone_s"], c["fin_zone_s"]
            tm = [zs + x for x in a["marques_s"]]
            ty = (a["types"] + ["0"] * len(tm))[: len(tm)]
            cm = m["_courbes"]
            tim = np.array([SC.around(cm["tim"], t) for t in g])
            rk = key.get("rendus") if isinstance(key, dict) else None
            k = rk.get(c["v"], {}) if isinstance(rk, dict) else {}
            for x in (
                k.get("evenements_avant_ecoute") or k.get("evenements") or []
            ):  # d. skeleton events
                t = x["t_s"] if "t_s" in x else zs + x["t_zone_s"]
                i = int(np.argmin(np.abs(g - t)))
                if abs(g[i] - t) > MARK_SNAP_S or not ok[i]:
                    continue
                ev["J"].append(J[i])
                ev["timbre"].append(SC.around(cm["tim"], t))
                ev["lab"].append(int(any(abs(t - u) <= MARK_SNAP_S for u in tm)))
            if not tm:
                continue
            idx = []
            for t, ty_ in zip(tm, ty):
                i = int(np.argmin(np.abs(g - t)))
                if abs(g[i] - t) <= MARK_SNAP_S and ok[i]:
                    idx.append((i, t, ty_))
            free = [j for j in range(len(g)) if ok[j] and min(abs(g[j] - t) for t in tm) > FREE_S]
            if not idx or not free:
                continue
            r = c["md5"]
            add("tous", "J", [-J[i] for i, _, _ in idx], [-J[j] for j in free], r)
            add(
                "tous",
                "proche_fin_de_zone",
                [-abs(g[i] - ze) for i, _, _ in idx],
                [-abs(g[j] - ze) for j in free],
                r,
            )
            add(
                "tous",
                "proche_debut_de_zone",
                [-abs(g[i] - zs) for i, _, _ in idx],
                [-abs(g[j] - zs) for j in free],
                r,
            )
            inner = [(i, t, y) for i, t, y in idx if zs + 2 < t < ze - 2]
            free_in = [j for j in free if zs + 2 < g[j] < ze - 2]
            if inner and free_in:
                add("interieur", "J", [-J[i] for i, _, _ in inner], [-J[j] for j in free_in], r)
                add(
                    "interieur",
                    "timbre",
                    [tim[i] for i, _, _ in inner],
                    [tim[j] for j in free_in],
                    r,
                )
            for i, t, y in idx:
                add(f"type_{y}", "J", [-J[i]], [-J[j] for j in free], r)
                add(f"type_{y}", "timbre", [tim[i]], [tim[j] for j in free], r)
    out = {}
    for group, d in agg.items():
        out[group] = {}
        for name, per in d.items():
            U = list(per.values())
            f = lambda s: sum(u[0] for u in s) / max(1, sum(u[1] for u in s))
            out[group][name] = dict(
                auc=f(U), ic95=boot_ci(U, f, 1000), rendus=len(U), paires=int(sum(u[1] for u in U))
            )
    lab = np.array(ev["lab"])
    if lab.sum() and (1 - lab).sum():
        Je, Te = np.array(ev["J"]), np.array(ev["timbre"])
        n, d = _auc_counts(-Je[lab == 1], -Je[lab == 0])
        n2, d2 = _auc_counts(Te[lab == 1], Te[lab == 0])
        out["evenements_du_squelette"] = dict(
            gestes=int(len(lab)), gestes_marques=int(lab.sum()), auc_J=n / d, auc_timbre=n2 / d2
        )
    return out


def all_renders(N):
    seen, rows = set(), []
    for p, e, L in N.listenings():
        for c, a, m in L:
            if c["md5"] in seen:
                continue
            seen.add(c["md5"])
            rows.append(m)
    return rows


def against_crossfade(N):
    """Share of renders whose measure is above the plain crossfade's."""
    rows = [m for m in all_renders(N) if "F_entree" in m]
    out = dict(n_rendus=len(rows))
    for x in ("entree", "arrivee", "dedans_moy", "dedans_min"):
        r = np.array([m[f"J_{x}"] for m in rows])
        f = np.array([m[f"F_{x}"] for m in rows])
        ok = np.isfinite(r) & np.isfinite(f)
        if ok.sum() < 3:
            continue
        out[x] = dict(
            n=int(ok.sum()),
            rendu_mediane=float(np.median(r[ok])),
            fondu_mediane=float(np.median(f[ok])),
            part_rendu_au_dessus=float(np.mean(r[ok] > f[ok])),
            wilcoxon_p=float(stats.wilcoxon(r[ok], f[ok]).pvalue),
        )
    return out


def run(N):
    """Every table of the results file, in a fixed order (the bootstrap draws depend on it)."""
    res = dict(pages_ecartees_reecrites_apres_export=N.dropped)
    res["accord_dans_la_page"] = {k: agreement(N, k, s) for k, s in MEASURES}
    res["meilleur_de_page"] = {k: best_of_page(N, k, s) for k, s in MEASURES}
    res["spearman_note_centree"] = {k: centred_spearman(N, k) for k, _ in MEASURES}
    res["marques"] = marks_auc(N)
    res["marques_controles"] = marks_controls(N)
    res["fondu"] = against_crossfade(N)
    rows = all_renders(N)
    res["rendus_mesures"] = len(rows)
    res["rendus_sans_audio"] = N.without_audio
    res["rendus_sans_cache"] = len(set(N.without_codes))
    lengths = [m["ze"] - m["zs"] for m in rows]
    res["longueur_zone_s"] = [
        float(np.min(lengths)),
        float(np.median(lengths)),
        float(np.max(lengths)),
    ]
    res["J_dedans_non_defini_zone_courte"] = int(
        sum(not np.isfinite(m["J_dedans_min"]) for m in rows)
    )
    return res


def report(res):
    """The written file: the headline numbers under "summary", the result under "full"
    (without the per-pair detail and the list of pages set aside)."""
    res = json.loads(json.dumps(res, default=float))
    m = res["marques"]
    f = res["fondu"]["dedans_min"]
    summary = dict(
        marks_auc=dict(
            judge=m["J"]["auc"],
            timbre=m["timbre"]["auc"],
            level=m["saut"]["auc"],
            marks=m["n_marques"],
            renders=m["n_rendus"],
        ),
        preferred_in_page={k: v.get("accord") for k, v in res["accord_dans_la_page"].items()},
        pairs_in_page=res["accord_dans_la_page"]["J_dedans_min"]["n_paires"],
        crossfade_weakest_junction_higher=1 - f["part_rendu_au_dessus"],
        position_only_auc=res["marques_controles"]["tous"]["proche_fin_de_zone"]["auc"],
    )
    full = {k: v for k, v in res.items() if k != "pages_ecartees_reecrites_apres_export"}
    full["accord_dans_la_page"] = {
        k: {x: y for x, y in v.items() if x != "detail"}
        for k, v in res["accord_dans_la_page"].items()
    }
    return dict(summary=summary, full=full)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--inventory", required=True)
    ap.add_argument("--alignment", required=True)
    ap.add_argument("--codes", required=True)
    ap.add_argument("--curves", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    N = Ratings(a.inventory, a.alignment, a.codes, a.curves, JunctionScorer(a.weights))
    json.dump(report(run(N)), open(a.out, "w"), indent=1, ensure_ascii=False)
    print("written", a.out)


if __name__ == "__main__":
    main()
