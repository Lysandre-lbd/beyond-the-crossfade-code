"""One row per grade of the listening study, without anything that identifies a listener or an excerpt file.

Same loading and same anonymous ids as analyse_answers.py. Columns: listener, role, group (the page, 1 to 6),
site_group (position of the page on the study site, drawn at random), pair, system (letter of the study design),
family ("final" is Ours on that page, "S_2_december" the earlier 8,000-step version of ours on page 3), before_after ("after" for Ours,
"before" for F2 and S_2_december, "reference" for the rest), repeated (1 for the second presentation of the repeated
excerpt), grade (1 to 5), presentation_order, and the listener's answers: knew_songs, headphones (per page),
heard_glitch (per excerpt), music_practice (once).

    python export_grades.py <answers.csv or folder> --key <key.json> --out <grades.csv> [--version 3]
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyse_answers as AA  # noqa

PAGE_QUESTIONS = ("knew_songs", "heard_glitch", "headphones", "music_practice")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("answers")
    p.add_argument("--key", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--version", type=int, default=3)
    a = p.parse_args()
    df, _, note = AA.load(a.answers, a.key, a.version)
    df = AA.anonymise(df)
    out = df.assign(
        listener=df["listener_id"],
        role=df["listener_role"].map(lambda r: AA.AUTHOR_ROLES.get(r, "external")),
        group=df["k_plan_group"],
        site_group=df["k_group"],
        pair=df["k_pair"],
        system=df["k_system"],
        family=df["fam"],
        before_after=df["fam"].map(
            lambda f: (
                "after" if f == "final" else ("before" if f in AA.BEFORE_FAMILIES else "reference")
            )
        ),
        repeated=df["k_repeated"].astype(int),
        grade=df["rating"].astype(int),
    )
    columns = [
        "listener",
        "role",
        "group",
        "site_group",
        "pair",
        "system",
        "family",
        "before_after",
        "repeated",
        "grade",
        "presentation_order",
    ]
    columns += [c for c in PAGE_QUESTIONS if c in out]
    out = out[columns].sort_values(
        ["role", "listener", "group", "presentation_order"], kind="stable"
    )
    out.to_csv(a.out, index=False)
    print(
        f"{len(out)} grades, {out['listener'].nunique()} listeners ({(out['role'] == 'external').sum()} grades from external listeners); "
        f"{note['rows_outside_version']} rows of other versions set aside"
    )


if __name__ == "__main__":
    main()
