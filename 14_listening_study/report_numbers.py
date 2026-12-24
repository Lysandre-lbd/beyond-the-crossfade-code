"""Numbers and figures of the listening study, as they appear in the report (section 4.3, Fig. 4, Fig. 5 and Table 3).

Reads the anonymised grades (export_grades.py); external listeners only, without the second presentation of the
repeated clip. Writes the mean grade per system (Fig. 4a) and per page (Table 3), the paired differences per
listener with a 95 % bootstrap interval and an exact one-sided Wilcoxon test (Fig. 4b), Ours minus the 8 s crossfade
page by page, the Holm correction over the four planned tests, the counts of top and low grades, the favourite clips
(Fig. 5a), the "I heard a defect or a cut" box, the listener profile, and the mean grade next to the FAD ratio of 13_metrics
(Fig. 5b) if that table is there.
Systems are printed under the report's names, with the label of the `family` column of grades.csv in brackets
("final" is Ours on that page).

    python 14_listening_study/report_numbers.py [--grades results/14_listening_study/grades.csv] [--out .../report_numbers.md]

Standard library only. If matplotlib is installed, fig4.png and fig5.png are saved next to the output file.
"""

import argparse
import csv
import itertools
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_GRADES = ROOT / "results" / "14_listening_study" / "grades.csv"
DEFAULT_OUT = ROOT / "results" / "14_listening_study" / "report_numbers.md"
DEFAULT_FAD = ROOT / "results" / "13_metrics" / "zone_situate.csv"

SEED = 0  # seed of the bootstrap
N_BOOTSTRAP = 10000
PAGES = range(1, 7)

# The systems, in the order in which their bootstrap intervals are drawn (one generator: do not reorder).
SYSTEMS = [
    ("C", "hard cut"),
    ("G", "pretrained inpainting"),
    ("X", "8 s crossfade"),
    ("Xplus", "beat-aligned crossfade with band-wise fades"),
    ("F2", "pair model alone"),
    ("final", "full system"),
]
NAMES = dict(SYSTEMS, S_2_december="earlier 8,000-step version of ours, page 3")
# Names of the report, and the order of Fig. 4a (display only).
REPORT = dict(C="CUT", G="INP", X="XF", Xplus="XF+", F2="PM", final="Ours", S_2_december="earlier Ours")
DISPLAY_ORDER = ["C", "G", "X", "F2", "Xplus", "final"]
COLOURS = dict(
    C="0.45", G="tab:olive", X="tab:orange", Xplus="tab:orange", F2="lightsteelblue", final="tab:blue"
)


def label(family):
    """Report name with the label of grades.csv in brackets: "INP (G)"."""
    return f"{REPORT[family]} ({family})"

# System S (the full system with the pair model) was graded on two pages: (page, family).
CLIPS_SYSTEM_S = [(1, "final"), (3, "S_2_december")]

# Paired comparisons of Fig. 4b and of the text: (first, second).
COMPARISONS = [
    ("final", "G"),
    ("final", "C"),
    ("final", "X"),
    ("final", "Xplus"),
    ("final", "F2"),
    ("F2", "G"),
    ("X", "G"),
    ("Xplus", "X"),
]

# The four planned one-sided tests: (name, first, second, pages). None = every page where both appear.
PLANNED = [
    ("H1: final − X", "final", "X", None),
    ("H2: final − G", "final", "G", None),
    ("H3: F2 − X", "F2", "X", None),
    ("H3: S_2_december − X", "S_2_december", "X", [3]),
]

# Pages where Ours has no pair model.
PAGES_WITHOUT_PAIR_MODEL = [4, 5, 6]

# The three clips of ours made with an 8,000-step pair model: (page, family).
CLIPS_8000_STEPS = [(1, "final"), (2, "final"), (3, "S_2_december")]

# Fig. 5b: our label -> rows of the FAD table of 13_metrics (its system letters).
FAD_SYSTEMS = [("G", ["G"]), ("F2", ["P"]), ("final", ["S", "F1", "F6"])]

TOP_GRADE = 5
LOW_GRADES = (1, 2)

# Pages where the beat-aligned crossfade is present.
PAGES_WITH_XPLUS = [2, 4, 5, 6]

# Page 1: one of the pairs we tuned on.
DEVELOPMENT_PAGE = 1

# Order of the bars of Fig. 5a.
FAVOURITE_ORDER = ["final", "Xplus", "F2", "X", "C", "G"]


def read_grades(path):
    """Return (all rows of external listeners, the same without the repeated clip)."""
    with open(path, newline="", encoding="utf-8") as f:
        external = [r for r in csv.DictReader(f) if r["role"] == "external"]
    return external, [r for r in external if r["repeated"] == "0"]


def bootstrap_interval(values, rng):
    """95 % percentile interval of the mean, resampling the listeners."""
    means = sorted(statistics.mean(rng.choices(values, k=len(values))) for _ in range(N_BOOTSTRAP))
    return means[int(0.025 * N_BOOTSTRAP)], means[int(0.975 * N_BOOTSTRAP)]


def wilcoxon_greater(differences):
    """Exact one-sided Wilcoxon signed-rank test (differences above 0); zeros dropped, ties share their mean rank."""
    d = [x for x in differences if x != 0]
    if not d:
        return 1.0
    ordered = sorted(abs(x) for x in d)
    rank = {
        v: statistics.mean(i + 1 for i, y in enumerate(ordered) if y == v) for v in set(ordered)
    }
    ranks = [rank[abs(x)] for x in d]
    observed = sum(r for r, x in zip(ranks, d) if x > 0)
    count = 0
    for signs in itertools.product((0, 1), repeat=len(ranks)):
        if sum(r for r, s in zip(ranks, signs) if s) >= observed - 1e-9:
            count += 1
    return count / 2 ** len(ranks)


def holm(p_values):
    """{name: p} -> {name: Holm-adjusted p}."""
    ordered = sorted((p, name) for name, p in p_values.items())
    adjusted, current = {}, 0.0
    for i, (p, name) in enumerate(ordered):
        current = max(current, min(1.0, (len(ordered) - i) * p))
        adjusted[name] = current
    return adjusted


class Study:
    def __init__(self, rows):
        self.listeners = sorted({r["listener"] for r in rows})
        self.grade = defaultdict(dict)  # (page, family) -> {listener: grade}
        self.pair = {}  # page -> "songXX → songYY"
        for r in rows:
            self.grade[(int(r["group"]), r["family"])][r["listener"]] = float(r["grade"])
            self.pair[int(r["group"])] = r["pair"]
        self.rng = random.Random(SEED)

    def pages(self, family):
        return [k for k in PAGES if (k, family) in self.grade]

    def page_mean(self, page, family):
        return statistics.mean(self.grade[(page, family)].values())

    def pooled(self, family):
        """Mean grade of a system over all its pages, with a bootstrap interval over listeners."""
        return self.pooled_clips([(k, family) for k in self.pages(family)])

    def pooled_clips(self, clips):
        """The same over a list of (page, family) clips."""
        per_listener = [
            statistics.mean(self.grade[clip][l] for clip in clips) for l in self.listeners
        ]
        low, high = bootstrap_interval(per_listener, self.rng)
        return dict(
            pages=[k for k, _ in clips], mean=statistics.mean(per_listener), low=low, high=high
        )

    def summary(self, per_listener, pages):
        low, high = bootstrap_interval(per_listener, self.rng)
        return dict(
            pages=pages,
            mean=statistics.mean(per_listener),
            low=low,
            high=high,
            positive=sum(x > 0 for x in per_listener),
            negative=sum(x < 0 for x in per_listener),
            zero=sum(x == 0 for x in per_listener),
            p=wilcoxon_greater(per_listener),
        )

    def difference(self, first, second, pages=None):
        """Per listener: mean over the shared pages of grade(first) - grade(second)."""
        if pages is None:
            pages = [k for k in PAGES if (k, first) in self.grade and (k, second) in self.grade]
        per_listener = [
            statistics.mean(self.grade[(k, first)][l] - self.grade[(k, second)][l] for k in pages)
            for l in self.listeners
        ]
        return self.summary(per_listener, pages)

    def grade_counts(self, family):
        """Top and low grades of a system over all its clips, and who gave the top grades and where."""
        grades = [(k, l, g) for k in self.pages(family) for l, g in self.grade[(k, family)].items()]
        top = [(k, l) for k, l, g in grades if g == TOP_GRADE]
        return dict(
            grades=len(grades),
            top=len(top),
            top_listeners=len({l for _, l in top}),
            top_pages=len({k for k, _ in top}),
            low=sum(g in LOW_GRADES for _, _, g in grades),
        )

    def favourites(self, pages=None):
        """How often a system's clip has a listener's highest grade of the page, ties shared.

        For each listener and page, the clips with the listener's highest grade share one point. A system is counted
        on its own pages only: {family: (points, listener-pages, share)}.
        """
        points = defaultdict(float)
        present = defaultdict(int)
        for k in pages or PAGES:
            families = [f for (page, f) in self.grade if page == k]
            for l in self.listeners:
                highest = max(self.grade[(k, f)][l] for f in families)
                best = [f for f in families if self.grade[(k, f)][l] == highest]
                for f in families:
                    present[f] += 1
                for f in best:
                    points[f] += 1 / len(best)
        return {f: (points[f], present[f], points[f] / present[f]) for f in present}

    def mean_without(self, family, page):
        """Mean grade of a system over its pages, one page left out."""
        return statistics.mean(
            g for k in self.pages(family) if k != page for g in self.grade[(k, family)].values()
        )

    def clips_minus_crossfade(self, clips):
        """Per listener: mean over the given (page, family) clips of the clip minus the X of its page."""
        per_listener = [
            statistics.mean(self.grade[(k, f)][l] - self.grade[(k, "X")][l] for k, f in clips)
            for l in self.listeners
        ]
        return self.summary(per_listener, [k for k, _ in clips])


def fad_table(path, pooled):
    """Rows of Fig. 5b: the listeners' mean grade and the MERT FAD ratio of 13_metrics, per system."""
    if not Path(path).exists():
        return None
    with open(path, newline="", encoding="utf-8") as f:
        ratio = {
            r["system"]: (float(r["fad_mert_ratio"]), int(r["songs"])) for r in csv.DictReader(f)
        }
    rows = []
    for family, letters in FAD_SYSTEMS:
        for letter in letters:
            if letter in ratio:
                rows.append(
                    (family, letter, pooled[family]["mean"], ratio[letter][0], ratio[letter][1])
                )
    return rows


def signed(x, digits=2):
    return f"{x:+.{digits}f}".replace("-", "−")


def difference_row(name, d):
    pages = ", ".join(str(k) for k in d["pages"])
    return (
        f"| {name} | {pages} | {signed(d['mean'])} | {signed(d['low'])} to {signed(d['high'])} | "
        f"{d['positive']} / {d['negative']} / {d['zero']} | {d['p']:.4f} |"
    )


DIFF_HEADER = [
    "| Difference | Pages | Mean per listener | 95 % interval | Listeners + / − / = | one-sided Wilcoxon p |",
    "|---|---|---|---|---|---|",
]


def build(study, external_rows, rows, fad_path):
    pooled = {f: study.pooled(f) for f, _ in SYSTEMS}
    pooled["S_2_december"] = study.pooled("S_2_december")
    system_s = study.pooled_clips(CLIPS_SYSTEM_S)
    paired = {(a, b): study.difference(a, b) for a, b in COMPARISONS}
    per_pair = {k: study.difference("final", "X", [k]) for k in PAGES}
    planned = {name: study.difference(a, b, pages) for name, a, b, pages in PLANNED}
    adjusted = holm({name: d["p"] for name, d in planned.items()})
    without_pair_model = {
        b: study.difference("final", b, PAGES_WITHOUT_PAIR_MODEL) for b in ("G", "X")
    }
    long_training = study.clips_minus_crossfade(CLIPS_8000_STEPS)

    md = [
        "# Listening study: the numbers of the report",
        "",
        f"External listeners: {len(study.listeners)}; grades: {len(rows)} (the second presentation of the repeated "
        f"clip is left out; the authors' grades are not used). Bootstrap: {N_BOOTSTRAP} resamples of the listeners, "
        f"seed {SEED}, one generator for all the intervals. Systems: name of the report, label of `grades.csv` in brackets.",
        "",
        "## Mean grade per system, all its pages pooled (Fig. 4a)",
        "",
        "| System | Pages | Mean grade | 95 % interval |",
        "|---|---|---|---|",
    ]
    for f in DISPLAY_ORDER + ["S_2_december"]:
        p = pooled[f]
        md.append(
            f"| {label(f)}: {NAMES[f]} | {len(p['pages'])} ({', '.join(map(str, p['pages']))}) | {p['mean']:.2f} | "
            f"{p['low']:.2f} to {p['high']:.2f} |"
        )
    md.append(
        f"| system S (Ours on page 1, earlier Ours on page 3) | 2 (1, 3) | {system_s['mean']:.2f} | "
        f"{system_s['low']:.2f} to {system_s['high']:.2f} |"
    )

    families = DISPLAY_ORDER + ["S_2_december"]
    md += [
        "",
        "## Mean grade on each page (Table 3)",
        "",
        "| Page | Pair | " + " | ".join(label(f) for f in families) + " |",
        "|---|---|" + "---|" * len(families),
    ]
    for k in PAGES:
        cells = [f"{study.page_mean(k, f):.1f}" if (k, f) in study.grade else "–" for f in families]
        md.append(f"| {k} | {study.pair[k]} | " + " | ".join(cells) + " |")

    md += [
        "",
        "## Paired differences per listener, on the pages where both systems appear (Fig. 4b)",
        "",
    ] + DIFF_HEADER
    md += [difference_row(f"{REPORT[a]} − {REPORT[b]}", paired[(a, b)]) for a, b in COMPARISONS]

    md += ["", "## Ours minus the 8 s crossfade, page by page (text; no figure)", ""] + DIFF_HEADER
    md += [difference_row(f"Ours − XF, page {k}", per_pair[k]) for k in PAGES]
    md += [
        "",
        f"Mean grade without page {DEVELOPMENT_PAGE} (one of the pairs we tuned on): "
        f"Ours {study.mean_without('final', DEVELOPMENT_PAGE):.2f}, "
        f"XF {study.mean_without('X', DEVELOPMENT_PAGE):.2f}.",
    ]

    md += [
        "",
        "## The four planned tests, with the Holm correction",
        "",
        "| Test | Pages | Mean per listener | Listeners + / − / = | one-sided Wilcoxon p | Holm p |",
        "|---|---|---|---|---|---|",
    ]
    for (name, d), (_, a, b, _) in zip(planned.items(), PLANNED):
        shown = f"{name.split(':')[0]}: {REPORT[a]} − {REPORT[b]}"
        md.append(
            f"| {shown} | {', '.join(map(str, d['pages']))} | {signed(d['mean'])} | "
            f"{d['positive']} / {d['negative']} / {d['zero']} | {d['p']:.4f} | {adjusted[name]:.4f} |"
        )

    md += ["", "## Pages without a pair model (4 to 6)", ""] + DIFF_HEADER
    md += [difference_row(f"Ours − {REPORT[b]}", without_pair_model[b]) for b in ("G", "X")]

    md += [
        "",
        "## The three clips of ours made with an 8,000-step pair model, minus the crossfade of their page",
        "",
        "Ours on pages 1 and 2, and the earlier 8,000-step version of ours on page 3. This reading was made after seeing "
        "the results.",
        "",
    ] + DIFF_HEADER
    md.append(difference_row("8,000-step clips − XF", long_training))

    md += [
        "",
        f"## Top grades ({TOP_GRADE}) and low grades ({' or '.join(map(str, LOW_GRADES))}) per system (unplanned count)",
        "",
        "| System | Grades | Top grades | Share | Listeners who gave one | Pages with one | Low grades | Share |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for f in families:
        c = study.grade_counts(f)
        md.append(
            f"| {label(f)} | {c['grades']} | {c['top']} | {c['top'] / c['grades']:.2f} | {c['top_listeners']} | "
            f"{c['top_pages']} | {c['low']} | {c['low'] / c['grades']:.2f} |"
        )

    favourite = study.favourites()
    favourite_xplus = study.favourites(PAGES_WITH_XPLUS)
    md += [
        "",
        "## Favourite clips (Fig. 5a; unplanned count)",
        "",
        "For each listener and each page, the clip or clips with the listener's highest grade of the page share one "
        "point (ties shared). A system is counted on its own pages: its share is its points divided by the number of "
        "listener-pages where it is present. All the clips of a page compete, the earlier version of ours included.",
        "",
        "| System | Points | Listener-pages | Share | Share on the pages with XF+ "
        f"({', '.join(map(str, PAGES_WITH_XPLUS))}) |",
        "|---|---|---|---|---|",
    ]
    for f in FAVOURITE_ORDER + ["S_2_december"]:
        points, present, share = favourite[f]
        on_xplus = f"{favourite_xplus[f][2]:.2f}" if f in favourite_xplus else "–"
        md.append(f"| {label(f)} | {points:.2f} | {present} | {share:.2f} | {on_xplus} |")

    md += [
        "",
        '## "I heard a defect or a cut" box',
        "",
        "| System | Ticked | Grades | Share |",
        "|---|---|---|---|",
    ]
    ticked = defaultdict(list)
    for r in rows:
        ticked[r["family"]].append(r["heard_glitch"] == "1")
    for f in families:
        md.append(
            f"| {label(f)} | {sum(ticked[f])} | {len(ticked[f])} | {sum(ticked[f]) / len(ticked[f]):.2f} |"
        )

    md += ["", "## The listeners", ""]
    practice = Counter({r["listener"]: r["music_practice"] for r in external_rows}.values())
    md.append(
        "Music practice (asked once): "
        + ", ".join(f"{v} {k}" for k, v in practice.most_common())
        + "."
    )
    for column, title in (("headphones", "Listening on"), ("knew_songs", "Knew the songs")):
        per_page = Counter(
            v for v in {(r["listener"], r["group"]): r[column] for r in external_rows}.values()
        )
        per_listener = defaultdict(set)
        for r in external_rows:
            per_listener[r["listener"]].add(r[column])
        line = (
            f"{title} (asked on each page; {sum(per_page.values())} answers): "
            + ", ".join(f"{v} {k}" for k, v in per_page.most_common())
            + "."
        )
        if all(len(s) == 1 for s in per_listener.values()):
            same = Counter(next(iter(s)) for s in per_listener.values())
            line += (
                " Every listener gave the same answer on all pages: "
                + ", ".join(f"{v} listeners {k}" for k, v in same.most_common())
                + "."
            )
        md.append(line)

    fad = fad_table(fad_path, pooled)
    md += ["", "## Listeners against FAD, per system (Fig. 5b)", ""]
    if fad is None:
        md.append(
            f"The FAD table ({Path(fad_path).name}, written by 13_metrics) was not found: this table is skipped."
        )
    else:
        md += [
            "The FAD ratio is the MERT FAD of the system's renders to real passages of the same songs, divided by the "
            "FAD of real music to itself (column `fad_mert_ratio` of `results/13_metrics/zone_situate.csv`). It is "
            "computed on all renders of a system, not only on the graded clips. Ours is system S on "
            "page 1, F1 on pages 2 and 3 and F6 on pages 4 to 6: the FAD table has one row for each, and Fig. 5b "
            "plots their mean (last row).",
            "",
            "| System (listening study) | System (FAD table) | Listeners' mean grade | FAD ratio | Songs |",
            "|---|---|---|---|---|",
        ]
        md += [
            f"| {label(f)} | {letter} | {grade:.2f} | {ratio:.2f} | {songs} |"
            for f, letter, grade, ratio, songs in fad
        ]
        ours = [(letter, ratio) for f, letter, _, ratio, _ in fad if f == "final"]
        if ours:
            md.append(
                f"| {label('final')}, as plotted: mean of its rows | {', '.join(l for l, _ in ours)} | "
                f"{pooled['final']['mean']:.2f} | {statistics.mean(r for _, r in ours):.2f} | – |"
            )

    figure_data = dict(pooled=pooled, paired=paired, favourite=favourite, fad=fad)
    return "\n".join(md) + "\n", figure_data


def pyplot():
    """matplotlib.pyplot without a display, or None if matplotlib is not installed."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    return plt


def save_figure_4(plt, data, path):
    """Fig. 4: (a) mean grade per system, (b) paired differences per listener."""
    fig, (a, c) = plt.subplots(1, 2, figsize=(9, 3.6), gridspec_kw=dict(width_ratios=[5, 3.5]))

    pooled = [data["pooled"][f] for f in DISPLAY_ORDER]
    means = [p["mean"] for p in pooled]
    errors = [[p["mean"] - p["low"] for p in pooled], [p["high"] - p["mean"] for p in pooled]]
    colours = [COLOURS[f] for f in DISPLAY_ORDER]
    a.bar(range(len(DISPLAY_ORDER)), means, yerr=errors, color=colours, capsize=3)
    a.set_xticks(range(len(DISPLAY_ORDER)))
    a.set_xticklabels([f"{REPORT[f]}\n({len(p['pages'])})" for f, p in zip(DISPLAY_ORDER, pooled)])
    for i, m in enumerate(means):
        a.text(i, 4.75, f"{m:.1f}", ha="center", fontsize=9)
    a.set_ylim(1, 5)
    a.set_ylabel("mean grade (1–5)")
    a.set_title("(a) all grades, per system")

    shown = [("final", "G"), ("final", "C"), ("final", "X"), ("final", "Xplus")]
    for i, key in enumerate(shown):
        d = data["paired"][key]
        c.errorbar(
            d["mean"],
            i,
            xerr=[[d["mean"] - d["low"]], [d["high"] - d["mean"]]],
            fmt="o",
            color="tab:blue",
            capsize=3,
        )
        c.text(2.45, i, f"{d['positive']}/{d['negative']}", va="center", fontsize=9)
    c.axvline(0, color="0.3", linewidth=0.8)
    c.set_yticks(range(len(shown)))
    c.set_yticklabels([f"{REPORT[x]} − {REPORT[y]}" for x, y in shown])
    c.invert_yaxis()
    c.set_xlim(-1.2, 3.0)
    c.set_xlabel("difference per listener (for / against on the right)", fontsize=9)
    c.set_title("(b) paired, per listener")

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_figure_5(plt, data, path):
    """Fig. 5: (a) favourite clips per system, (b) FAD ratio per system (if the FAD table is there)."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.6), gridspec_kw=dict(width_ratios=[5, 3.5]))

    shares = [100 * data["favourite"][f][2] for f in FAVOURITE_ORDER]
    colours = [COLOURS[f] for f in FAVOURITE_ORDER]
    a.bar(range(len(FAVOURITE_ORDER)), shares, color=colours)
    a.set_xticks(range(len(FAVOURITE_ORDER)))
    a.set_xticklabels([REPORT[f] for f in FAVOURITE_ORDER])
    for i, s in enumerate(shares):
        a.text(i, s + 1.5, f"{s:.0f}", ha="center", fontsize=9)
    a.set_ylim(0, 50)
    a.set_ylabel("favourite of the page (%)")
    a.set_title("(a) listeners: whose clip is the favourite")

    ratio = defaultdict(list)
    for family, _, _, value, _ in data["fad"] or []:
        ratio[family].append(value)
    shown = [f for f, _ in FAD_SYSTEMS if f in ratio]
    values = [statistics.mean(ratio[f]) for f in shown]
    b.bar(range(len(shown)), values, color=[COLOURS[f] for f in shown])
    b.set_xticks(range(len(shown)))
    b.set_xticklabels([REPORT[f] for f in shown])
    for i, v in enumerate(values):
        b.text(i, v + 0.04, f"{v:.1f}", ha="center", fontsize=9)
    b.set_ylim(1, 2.8)
    b.set_ylabel("distance (1 = real music)")
    b.set_title("(b) FAD to real music")

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--grades", default=str(DEFAULT_GRADES), help="grades.csv written by export_grades.py"
    )
    p.add_argument(
        "--out", default=str(DEFAULT_OUT), help="markdown file to write; the figures go next to it"
    )
    p.add_argument(
        "--fad",
        default=str(DEFAULT_FAD),
        help="FAD table of 13_metrics (zone_situate.csv), for Fig. 5b",
    )
    a = p.parse_args()
    external_rows, rows = read_grades(a.grades)
    study = Study(rows)
    md, figure_data = build(study, external_rows, rows, a.fad)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md, encoding="utf-8")
    print(md)
    plt = pyplot()
    if plt is None:
        print("matplotlib is not installed: fig4.png and fig5.png are not drawn")
        return
    for save, name in ((save_figure_4, "fig4.png"), (save_figure_5, "fig5.png")):
        save(plt, figure_data, out.with_name(name))
        print(f"figure: {out.with_name(name)}")


if __name__ == "__main__":
    main()
