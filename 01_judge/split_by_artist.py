"""Step 2 of the judge: split the previews into training, validation and test, by artist.

No artist is in two sets, so the judge cannot succeed on the test by recognising an artist.

Usage:
    python split_by_artist.py --songs my_songs.csv --out ../work/judge/split.csv
`--songs` needs the columns `id`, `artist`, `kept` (yes/no).
"""
import argparse
import csv
import random
from collections import Counter
from pathlib import Path

# ---- settings
SEED = 2026                    # seed of the shuffle of the artists
HELD_OUT_SHARE = 0.10          # 80 / 10 / 10 % of the songs
# artists with 43 songs or more go to training, so that no artist weighs more than 5 % of the test set
BIG_ARTIST_MIN_SONGS = 43
FILL_ORDER = ("test", "validation")   # test is filled first


def read_kept_songs(path):
    with open(path, newline="") as handle:
        return [row for row in csv.DictReader(handle) if row["kept"] == "yes"]


def assign_artists(songs_per_artist, n_songs):
    """Big artists -> training. The others, shuffled, fill test then validation up to 10 % each."""
    big = {artist for artist, n in songs_per_artist.items() if n >= BIG_ARTIST_MIN_SONGS}
    others = sorted(artist for artist in songs_per_artist if artist not in big)
    random.Random(SEED).shuffle(others)
    target = int(HELD_OUT_SHARE * n_songs)
    assignment = {artist: "training" for artist in big}
    filled = {part: 0 for part in FILL_ORDER}
    for artist in others:
        part = next((p for p in FILL_ORDER if filled[p] < target), "training")
        assignment[artist] = part
        if part in filled:
            filled[part] += songs_per_artist[artist]
    return assignment


def split_songs(songs):
    songs_per_artist = Counter(song["artist"] for song in songs)
    assignment = assign_artists(songs_per_artist, len(songs))
    return [{"id": song["id"], "split": assignment[song["artist"]]} for song in songs]


def check_split(rows, songs):
    """No artist in two sets (the point of the split)."""
    artist_of = {song["id"]: song["artist"] for song in songs}
    sets_per_artist = {}
    for row in rows:
        sets_per_artist.setdefault(artist_of[row["id"]], set()).add(row["split"])
    assert all(len(sets) == 1 for sets in sets_per_artist.values()), "an artist is in two sets"
    return Counter(row["split"] for row in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--songs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    songs = read_kept_songs(args.songs)
    rows = split_songs(songs)
    print(dict(check_split(rows, songs)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", "split"])
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda row: row["id"]))


if __name__ == "__main__":
    main()
