"""The measures of hits.py and run_song.py gathered as CSV tables. Numbers only.

python tables.py        reads work/08_concert_drummer/<song id>/{hits.json, excerpt.json, whole_song.json} (those that exist)
                        writes results/appendix_B/08_concert_drummer/{hits.csv, excerpts.csv, whole_songs.csv}
"""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "work/08_concert_drummer"
OUT = ROOT / "results/appendix_B/08_concert_drummer"
# hits.py: kick, kick + hi-hat, snare, snare + hi-hat, hi-hat, cymbal, unknown
KINDS = ("K", "KH", "S", "SH", "H", "Y", "?")


def write(name, header, rows):
    if rows:
        with open(OUT / name, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rows)
        print(name, len(rows), "rows")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    hits, excerpts, songs = [], [], []
    for folder in sorted(p for p in WORK.iterdir() if p.is_dir()):
        if (folder / "hits.json").exists():
            d = json.load(open(folder / "hits.json"))
            hits.append(
                [d["song"], d["attacks"]]
                + [d["by_kind"].get(k, 0) for k in KINDS]
                + [d["clean"].get(k, 0) for k in KINDS]
            )
        if (folder / "excerpt.json").exists():
            d = json.load(open(folder / "excerpt.json"))
            c = d["common"]
            for degree, a in d["degrees"].items():
                excerpts.append(
                    [
                        d["song"],
                        d["excerpt"]["start_s"],
                        d["excerpt"]["end_s"],
                        degree,
                        c["gains_db"]["voice"],
                        c["gains_db"]["added_over_original_drums"],
                        a["added_drums_vs_mix_db"],
                        a["voice_vs_mix_db"],
                        a["other_vs_mix_db"],
                        a["extra_onsets"],
                        a["loudness_lufs"],
                        a["limiter_db"],
                        c["correlations"].get(f"{degree}/{int(degree) - 1}", ""),
                        c["correlations"].get(f"{degree}/0", ""),
                    ]
                )
        if (folder / "whole_song.json").exists():
            d = json.load(open(folder / "whole_song.json"))
            w = d["drums_minus_voice_worst_sung_3s_db"]
            songs.append(
                [
                    d["song"],
                    d["degree"],
                    d["voice_gain_db"],
                    d["added_over_original_drums_db"],
                    d["layer_at_minus_5db_vs_original_drums_db"],
                    w["original"],
                    w["with_layer_at_minus_5db"],
                    d["sung_windows"],
                    d["layer_peak"],
                    len(d["sections"]),
                ]
            )
    write(
        "hits.csv",
        ["song", "attacks"] + [f"kind_{k}" for k in KINDS] + [f"clean_{k}" for k in KINDS],
        hits,
    )
    write(
        "excerpts.csv",
        [
            "song",
            "start_s",
            "end_s",
            "degree",
            "voice_gain_db",
            "added_over_original_drums_db",
            "added_drums_vs_mix_db",
            "voice_vs_mix_db",
            "other_vs_mix_db",
            "extra_onsets_vs_degree_0",
            "loudness_lufs",
            "limiter_db",
            "log_mel_correlation_with_previous_degree",
            "log_mel_correlation_with_degree_0",
        ],
        excerpts,
    )
    write(
        "whole_songs.csv",
        [
            "song",
            "degree",
            "voice_gain_db",
            "added_over_original_drums_db",
            "layer_at_minus_5db_vs_original_drums_db",
            "drums_minus_voice_worst_sung_3s_db_original",
            "drums_minus_voice_worst_sung_3s_db_with_layer",
            "sung_windows",
            "layer_peak",
            "sections",
        ],
        songs,
    )


if __name__ == "__main__":
    main()
