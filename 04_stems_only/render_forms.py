"""Render the four stems-only forms (keys F1 to F4) of one pair at one exit of A, and write what each edit does.

Usage:
  python render_forms.py <A> <B> [--exit-s 251.98 ...] [--forms F1 F2 F3 F4] [--songs-dir work/songs]
                         [--out work/pairs/<A>-<B>/04_stems_only]
  -> <out>/<form>_exit<t>.flac and <out>/report.json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import stems_only as S  # noqa

SNAP_S = 0.25  # a requested exit within 0.25 s of a downbeat is moved onto it


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--exit-s", type=float, nargs="*", default=None)
    p.add_argument("--forms", nargs="*", default=list(S.FORMS))
    p.add_argument("--songs-dir", type=Path, default=ROOT / "work" / "songs")
    p.add_argument("--out", type=Path, default=None)
    return p.parse_args()


def choose_exits(A, requested, pair_dir):
    """Each requested time on its downbeat if that is a valid exit, else the nearest valid exit (said in the report)."""
    valid = S.find_exits(A)
    if requested is None:
        choice = pair_dir / "choice.json"
        if not choice.exists():
            raise SystemExit(
                "no --exit-s and no choice.json; valid exits of A: "
                + ", ".join(f"{d['t']:.2f}" for d in valid)
            )
        requested = [float(json.load(open(choice))["exit_s"])]
    out = []
    for t in requested:
        tb = float(A.down[A.i_bar(t)])
        ok, d = S.check_exit(A, tb)
        if abs(tb - t) <= SNAP_S and ok:
            d["origin"] = f"requested {t:.2f} s, on its downbeat {tb:.2f} s"
            out.append(d)
            continue
        if not valid:
            raise SystemExit(f"{t:.2f} s is not a valid exit and A has none: {d}")
        near = min(valid, key=lambda v: abs(v["t"] - t))
        near = dict(near)
        near["origin"] = (
            f"requested {t:.2f} s is not a valid exit ({d['boundary_why']}; voice ok {d['voice_ok']}; drums ok {d['drums_ok']}): nearest valid exit {near['t']:.2f} s"
        )
        out.append(near)
    return out


def main():
    a = parse_args()
    A, B = S.Song(a.songs_dir / a.a), S.Song(a.songs_dir / a.b)
    pair_dir = ROOT / "work" / "pairs" / f"{a.a}-{a.b}"
    out_dir = a.out or pair_dir / "04_stems_only"
    out_dir.mkdir(parents=True, exist_ok=True)
    gB = S.B_gain(A, B)
    report = dict(pair=f"{a.a}-{a.b}", gain_B_db=round(20 * np.log10(gB), 2), exits=[], renders=[])
    for ex in choose_exits(A, a.exit_s, pair_dir):
        report["exits"].append(ex)
        for form in a.forms:
            r, y = S.render_form(A, B, form, ex, gB)
            if y is not None:
                f = out_dir / f"{form}_exit{ex['t']:.0f}.flac"
                sf.write(f, y, S.SR, subtype="PCM_24")
                r["file"] = f.name
            report["renders"].append(r)
            print(
                form,
                f"exit {ex['t']:.2f}",
                "passes" if r["passes"] else "REFUSED",
                r["gates"],
                flush=True,
            )
    json.dump(
        report,
        open(out_dir / "report.json", "w"),
        indent=1,
        ensure_ascii=False,
        default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o),
    )


if __name__ == "__main__":
    sys.exit(main())
