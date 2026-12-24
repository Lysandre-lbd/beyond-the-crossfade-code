"""The listening pages of the pilot blind test: 12 clips (4 systems × 3 pairs) + 3 repeats (one per pair, system drawn
at random). Audio files get random 6-character names; a repeat is a copy under another name. One page per listener,
each with its own order. The key (which clip is which system) goes to its own file, never into a page.
The page exports a CSV: clip, rating, marks_s, plays.

    python make_pages.py --clips work/blind_test/clips --out work/blind_test/pages --key work/blind_test/key.json [--no-audio]
"""

import argparse
import json
import random
import string
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

# ---- settings
PAIRS = ["song05-song08", "song03-song02", "song17-song20"]
SYSTEMS = ["X", "G", "P", "S"]
NAME_SEED = 9302  # random names and repeated systems
ORDER_SEED = 9300  # order of listener n: random.Random(9300 + n)
RESHUFFLE_SEED = 9400  # if listener 2's order shares more than one position with listener 1's
MAX_SHARED_POSITIONS = 1
MP3_BITRATE = "192k"

HTML = (HERE / "page_template.html").read_text(encoding="utf-8")


def random_name(rng):
    return "".join(rng.choice(string.ascii_lowercase + string.digits) for _ in range(6))


def draw_key(pairs=PAIRS, systems=SYSTEMS):
    """Names for the 12 clips and the 3 repeats, in a fixed order of draws."""
    rng = random.Random(NAME_SEED)
    key = dict(clips={}, repeats={}, orders={}, written_before_listening=True)
    for p in pairs:
        for s in systems:
            key["clips"][random_name(rng)] = dict(pair=p, system=s, clip=f"{p}_{s}", repeat=False)
        s = rng.choice(systems)
        key["clips"][random_name(rng)] = dict(pair=p, system=s, clip=f"{p}_{s}", repeat=True)
        key["repeats"][p] = s
    return key


def draw_orders(key):
    """One order per listener; listener 2's order is reshuffled until it shares at most one position."""
    names = list(key["clips"])
    for n in (1, 2):
        order = names[:]
        random.Random(ORDER_SEED + n).shuffle(order)
        seed = RESHUFFLE_SEED
        while (
            n == 2
            and sum(a == b for a, b in zip(order, key["orders"]["listener1"]))
            > MAX_SHARED_POSITIONS
        ):
            seed += 1
            random.Random(seed).shuffle(order)
        key["orders"][f"listener{n}"] = order
    return key


def write_audio(key, clips_dir, audio_dir):
    """MP3 copies under the random names, metadata stripped."""
    audio_dir.mkdir(parents=True, exist_ok=True)
    for name, d in key["clips"].items():
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-i",
                str(Path(clips_dir) / f"{d['clip']}.wav"),
                "-map_metadata",
                "-1",
                "-b:a",
                MP3_BITRATE,
                str(audio_dir / f"{name}.mp3"),
            ],
            check=True,
        )


def write_pages(key, out):
    for n in (1, 2):
        html = HTML.replace("__CLIPS__", json.dumps(key["orders"][f"listener{n}"])).replace(
            "__FICHIER__", f"listener{n}.csv"
        )
        (out / f"listener{n}.html").write_text(html, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--clips", default=str(ROOT / "work/blind_test/clips"))
    ap.add_argument("--out", default=str(ROOT / "work/blind_test/pages"))
    ap.add_argument("--key", default=str(ROOT / "work/blind_test/key.json"))
    ap.add_argument(
        "--no-audio",
        action="store_true",
        help="draw the key and write the pages, without converting audio",
    )
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    key = draw_orders(draw_key())
    if not a.no_audio:
        write_audio(key, a.clips, out / "audio")
    write_pages(key, out)
    json.dump(key, open(a.key, "w"), indent=1, ensure_ascii=False)
    print("pages", out, "clips", len(key["clips"]), "repeats", key["repeats"])


if __name__ == "__main__":
    main()
