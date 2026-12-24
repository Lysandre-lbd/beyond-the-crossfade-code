"""The tables of the medley analysis as CSV files, numbers only: no lyrics, no audio.

    python tables.py <medley folder> [<output folder>]        default output: results/appendix_B/09_medley_analysis/

Reads the JSON tables of <medley folder>/analysis/ (those that exist) and writes one CSV per table. Three things stay in the
JSON tables and are not copied: the few words kept in lyrics_map.json to recognise a run, and the per-bar pitch of the voice,
bass notes and chord names of the bar grids, the chord blocks and the ownership grids.
"""

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STEMS = ("vocals", "drums", "bass", "other")


def write(out, name, header, rows):
    with open(out / name, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(name, len(rows), "rows")


def calibration(A, out):
    w = json.load(open(A / "calibration_words.json"))
    a = json.load(open(A / "calibration_accompaniment.json"))
    rows = []
    for name, v in w["positive"].items():
        rows.append(
            ["words", "positive control (voice against mix)", name, v["score"], v["matched_words"]]
        )
    for name, v in w["negative_between_records"].items():
        rows.append(
            [
                "words",
                "negative control (two different songs)",
                name,
                v["score"],
                v["matched_words"],
            ]
        )
    for name, v in w["negative_shuffled"].items():
        rows.append(
            ["words", "negative control (shuffled words), highest of 20", name, v["max"], ""]
        )
    rows.append(["words", "threshold: which song", "", w["threshold_which_song"], ""])
    for name, v in w["threshold_which_place"].items():
        rows.append(["words", "threshold: which place of the song", name, v, ""])
    for name, v in a["negatives"].items():
        rows.append(
            [
                "accompaniment",
                "negative control (a record searched in another), highest",
                name,
                v["max"],
                v["windows"],
            ]
        )
    rows.append(
        [
            "accompaniment",
            "threshold: which song (99th percentile of the negatives)",
            "",
            a["threshold_which_song"],
            "",
        ]
    )
    write(
        out,
        "calibration.csv",
        ["measure", "what", "case", "score", "matched_words_or_windows"],
        rows,
    )


def lyrics_map(A, out):
    d = json.load(open(A / "lyrics_map.json"))
    keys = (
        "m0",
        "m1",
        "record",
        "r0",
        "r1",
        "score",
        "words",
        "tempo_ratio",
        "transposition",
        "rest_cents",
        "melody_agreement",
        "melody_control",
        "pitched_words",
        "confidence",
        "place_ambiguous",
        "margin_over_second",
    )
    rows = [[s.get(k, "") for k in keys] + ["kept"] for s in d["runs"]] + [
        [s.get(k, "") for k in keys] + ["dropped: " + s["reason"]] for s in d["dropped"]
    ]
    write(
        out,
        "lyrics_map.csv",
        [
            "medley_start_s",
            "medley_end_s",
            "record",
            "record_start_s",
            "record_end_s",
            "score",
            "matched_words",
            "tempo_ratio_to_record",
            "transposition_semitones",
            "rest_cents",
            "melody_agreement",
            "melody_control",
            "pitched_words",
            "confidence",
            "place_ambiguous",
            "margin_over_second",
            "status",
        ],
        rows,
    )


def accompaniment_map(A, out):
    d = json.load(open(A / "accompaniment_map.json"))
    records = list(d["windows"][0]["scores"])
    rows = [
        [
            f["m0"],
            f["m1"],
            f["record"] or "",
            f["score"],
            f["margin"],
            f["record_s"],
            f["transposition"],
            f["beat_level"],
        ]
        + [f["scores"][r] for r in records]
        for f in d["windows"]
    ]
    write(
        out,
        "accompaniment_map.csv",
        [
            "medley_start_s",
            "medley_end_s",
            "record_above_threshold",
            "best_score",
            "margin_over_second",
            "record_s",
            "transposition_semitones",
            "beat_level",
        ]
        + [f"score_{r}" for r in records],
        rows,
    )


def provenance(A, out):
    d = json.load(open(A / "provenance.json"))
    rows = []
    for p in d["passages"]:
        for stem, r in p["stems"].items():
            rows.append(
                [
                    p["record"],
                    *p["medley"],
                    *p["record_s"],
                    stem,
                    r.get("onsets", ""),
                    r.get("drift_ms", ""),
                    r.get("spectrum", ""),
                    r.get("voice_cents", ""),
                    r.get("transposition", ""),
                    r["verdict"],
                ]
            )
    write(
        out,
        "provenance.csv",
        [
            "record",
            "medley_start_s",
            "medley_end_s",
            "record_start_s",
            "record_end_s",
            "stem",
            "onset_correlation",
            "drift_ms",
            "spectrum_correlation",
            "voice_gap_cents",
            "voice_transposition_semitones",
            "verdict",
        ],
        rows,
    )


def bar_grid(A, out):
    for f in sorted(A.glob("bar_grid_*.json")):
        d = json.load(open(f))
        rows = [
            [m["t0"], m["t1"], m["beats"], round(m["bpm"], 1)]
            + [m["levels"][p] for p in STEMS]
            + [int(m["present"][p]) for p in STEMS]
            + [m["sung"], m["chord_quality"], m["words"]]
            for m in d["bars"]
        ]
        write(
            out,
            f.stem + ".csv",
            ["bar_start_s", "bar_end_s", "beats", "bpm"]
            + [f"level_{p}_dB" for p in STEMS]
            + [f"present_{p}" for p in STEMS]
            + ["sung_share", "chord_cosine", "words_sung"],
            rows,
        )


def chord_blocks(A, out):
    d = json.load(open(A / "chord_blocks.json"))
    records = [k for k, v in d["blocks"][0].items() if isinstance(v, dict)]
    rows = [
        [b["t0"], b["t1"], int(b["free"])]
        + [x for r in records for x in (b[r]["cos"], b[r]["at_s"], b[r]["p95"])]
        + [b["reading"]]
        for b in d["blocks"]
    ]
    write(
        out,
        "chord_blocks.csv",
        ["block_start_s", "block_end_s", "free_pulse"]
        + [f"{r}_{x}" for r in records for x in ("cosine", "at_s", "p95_of_record")]
        + ["reading"],
        rows,
    )


def junctions(A, out):
    d = json.load(open(A / "junctions.json"))["junctions"]
    write(
        out,
        "junctions.csv",
        [
            "outgoing",
            "incoming",
            "leaving_s",
            "leaving_rule",
            "recognised_s",
            "gone_s",
            "voice_end_s",
            "first_bar_without_drums_s",
            "without_voice_s",
            "length_s",
            "confidence_incoming",
        ],
        [
            [
                j["outgoing"],
                j["incoming"],
                j["leaving"],
                j["leaving_rule"],
                j["recognised"],
                j["gone"],
                j["voice_end"],
                j["first_bar_without_drums"],
                j["without_voice_s"],
                j["length_s"],
                j["confidence_incoming"],
            ]
            for j in d
        ],
    )
    rows = [
        [k + 1, m["t"], m["length"], m["voice"], m["chords"], m["drums"], m["bass"]]
        + [m["levels_dB"][p] for p in STEMS]
        + [m["words"]]
        for k, j in enumerate(d)
        for m in j["ownership_grid"]
    ]
    write(
        out,
        "ownership_grids.csv",
        ["junction", "bar_start_s", "bar_length_s", "voice", "chords", "drums", "bass"]
        + [f"level_{p}_dB" for p in STEMS]
        + ["words_sung"],
        rows,
    )


def same_soundtrack(A, out):
    d = json.load(open(A / "same_soundtrack.json"))
    rows = []
    for song, v in d["per_song"].items():
        for side, zone in (
            ("record", d["zones_records"][song]),
            ("medley", d["zones_medley"][song]),
        ):
            rows.append(
                [
                    song,
                    side,
                    *zone,
                    v[side]["bpm"],
                    v[side]["drums_minus_other"],
                    v[side]["bass_minus_other"],
                ]
            )
    write(
        out,
        "same_soundtrack_songs.csv",
        [
            "song",
            "side",
            "zone_start_s",
            "zone_end_s",
            "bpm",
            "drums_minus_other_dB",
            "bass_minus_other_dB",
        ],
        rows,
    )
    rows = [
        [pair, "between two songs", v["records"], v["medley"]]
        for pair, v in d["timbre_gaps_dB"].items()
    ]
    rows += [
        [song, "one song: record against medley", v["timbre_record_vs_medley_dB"], ""]
        for song, v in d["per_song"].items()
    ]
    write(
        out,
        "same_soundtrack_timbre.csv",
        ["songs", "what", "gap_on_records_dB", "gap_in_medley_dB"],
        rows,
    )


def main(folder, out=None):
    A = Path(folder) / "analysis"
    out = Path(out) if out else ROOT / "results/appendix_B/09_medley_analysis"
    out.mkdir(parents=True, exist_ok=True)
    for table, needs in (
        (calibration, "calibration_accompaniment.json"),
        (lyrics_map, "lyrics_map.json"),
        (accompaniment_map, "accompaniment_map.json"),
        (provenance, "provenance.json"),
        (bar_grid, ""),
        (chord_blocks, "chord_blocks.json"),
        (junctions, "junctions.json"),
        (same_soundtrack, "same_soundtrack.json"),
    ):
        if (A / needs).exists():  # bar grids: every one that was computed
            table(A, out)


if __name__ == "__main__":
    main(*sys.argv[1:3])
