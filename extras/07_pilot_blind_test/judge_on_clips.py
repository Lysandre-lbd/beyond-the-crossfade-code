"""The judge and the change of timbre on the 12 clips of the pilot blind test, with the measures of
07_blind_test/judge_vs_ears.py. Zone of each clip: [12 s, 12 s + L], the same for the four systems of a pair.

    python judge_on_clips.py --clips work/blind_test/clips --weights <judge weights> --codes <dir> --curves <dir> --out judge_on_clips.json [--cache-prefix blindtest_]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "07_blind_test"))  # sound_curves.py and judge_windows.py
import sound_curves as SC  # noqa
from judge_windows import JunctionScorer, load_codes  # noqa

# ---- settings
INSIDE_MARGIN_S = 8  # both 8 s windows inside the zone


def clip_measures(scorer, codes, curves, zone_start, zone_end):
    grid = np.arange(
        np.ceil(zone_start + INSIDE_MARGIN_S), np.floor(zone_end - INSIDE_MARGIN_S) + 1e-6, 1.0
    )
    Jg = scorer.curve(codes, [round(x, 3) for x in grid])
    return dict(
        J_entree=float(scorer.curve(codes, [zone_start])[0]),
        J_arrivee=float(scorer.curve(codes, [zone_end])[0]),
        J_dedans_min=float(np.nanmin(Jg)) if len(Jg) else None,
        J_dedans_moy=float(np.nanmean(Jg)) if len(Jg) else None,
        **SC.zone_summary(curves, zone_start, zone_end),
    )


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--clips", default=str(ROOT / "work/blind_test/clips"))
    ap.add_argument("--weights", required=True)
    ap.add_argument("--codes", required=True)
    ap.add_argument("--curves", required=True)
    ap.add_argument("--cache-prefix", default="blindtest_")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    meta = json.load(open(Path(a.clips) / "clips.json"))
    scorer = JunctionScorer(a.weights)
    out = {}
    for k, m in meta.items():
        f = Path(a.clips) / f"{k}.wav"
        zs, ze = m["zone_dans_extrait"]
        cache_key = f"{a.cache_prefix}{k}"
        codes = load_codes(a.codes, cache_key)
        if codes is None:
            from judge_windows import WindowEncoder

            codes = WindowEncoder(a.weights, a.codes).render(
                f, cache_key, extra=[zs, ze, zs - 8, ze - 8]
            )
        out[k] = dict(
            paire=m["paire"],
            systeme=m["systeme"],
            **clip_measures(scorer, codes, SC.curves(str(f), cache_key, a.curves), zs, ze),
        )
    json.dump(out, open(a.out, "w"), indent=1, ensure_ascii=False)
    print("written", a.out)


if __name__ == "__main__":
    main()
