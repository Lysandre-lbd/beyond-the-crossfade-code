"""The junctions of the medley: three instants per junction, set by rule, and a bar-by-bar ownership grid around each.

A junction = two neighbouring runs of the lyrics map attributed to two different records.
  1 "leaving":    the first bar, among the 16 before instant 3, where the drums fall at least 8 dB under their median of the
                  8 bars before and stay at least 6 dB under it; failing that, the start of the last sung phrase of the outgoing song.
  2 "recognised": the first word of the run of the incoming song.
  3 "gone":       the later of the end of the last sung phrase chained to the outgoing song (phrases less than 3 s apart) and
                  the first bar without drums that follows.
Ownership grid, from 8 bars before instant 1 to 8 bars after instant 2: the voice by the runs of the lyrics map, the chords by
the 4-bar blocks of chord_blocks.py; drums and bass are only "present" or "silence" (played again, they belong to no record).

    python junctions.py <medley folder> <bar grid table>     →  analysis/junctions.json
    (the bar grid of the whole medley, e.g. bar_grid_medley_0_567.json; also needs lyrics_map.json and chord_blocks.json)
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import Medley  # noqa

# ---- settings
PHRASE_GAP_S = 3.0
# a phrase starting within 0.3 s of the incoming run belongs to the incoming song
BEFORE_INCOMING_S = 0.3
NO_DRUMS_DB = 20.0  # a bar is without drums 20 dB under the loud level of the drums
SEARCH_BARS = 16
MEDIAN_BARS = 8
DROP_DB, STAY_DB = 8.0, 6.0
GRID_BARS = 8
OVERLAP_S = 0.3  # a run owns a bar if it overlaps it by more than 0.3 s


def outgoing_voice_end(s1, t2, segments):
    """(end of the last sung phrase chained to the outgoing run, start of that phrase)."""
    end = s1["m1"]
    phrase_start = s1["m1"]
    for a, b, *_ in segments:
        if a >= t2 - BEFORE_INCOMING_S:
            break
        if b > end and a <= end + PHRASE_GAP_S:
            end = b
            phrase_start = a
        elif a <= s1["m1"] <= b:
            phrase_start = a
    return end, phrase_start


def instants(s1, s2, segments, bar_t, drums, loud_drums):
    """The three instants of one junction. s1, s2: the outgoing and the incoming run of the lyrics map; segments: the sung
    phrases; bar_t, drums: start (s) and drum level (dB) of each bar; loud_drums: loud level of the drums (dB)."""
    t2 = s2["m0"]
    end, phrase_start = outgoing_voice_end(s1, t2, segments)
    # first bar without drums after the voice
    k = np.where((bar_t >= end - PHRASE_GAP_S) & (bar_t < t2) & (drums < loud_drums - NO_DRUMS_DB))[
        0
    ]
    without_drums = float(bar_t[k[0]]) if len(k) else None
    t3 = max(end, without_drums or 0.0)
    # instant 1: the drums fall
    i3 = int(np.searchsorted(bar_t, t3))
    t1 = None
    for i in range(max(MEDIAN_BARS, i3 - SEARCH_BARS), min(i3 + 1, len(bar_t))):
        before = np.median(drums[i - MEDIAN_BARS : i])
        if drums[i] <= before - DROP_DB and np.all(drums[i : i3 + 1] <= before - STAY_DB):
            t1 = float(bar_t[i])
            break
    rule = "fall of the drums" if t1 is not None else "start of the last sung phrase"
    if t1 is None:
        t1 = phrase_start
    return dict(
        outgoing=s1["record"],
        incoming=s2["record"],
        leaving=round(t1, 1),
        leaving_rule=rule,
        recognised=round(t2, 1),
        gone=round(t3, 1),
        voice_end=round(end, 1),
        first_bar_without_drums=without_drums,
        confidence_incoming=s2["confidence"],
        without_voice_s=round(t2 - end, 1),
    )


def role(record, outgoing, incoming):
    return "outgoing" if record == outgoing else "incoming" if record == incoming else "other song"


def ownership_grid(bars, runs, blocks, records, t0, t1, outgoing, incoming):
    """One row per bar from 8 bars before t0 (instant 1) to 8 bars after t1 (instant 2): who owns the voice (runs of the
    lyrics map) and the chords (blocks of chord_blocks.py), and whether drums and bass are present."""
    i0 = max(0, min(i for i, m in enumerate(bars) if m["t1"] > t0) - GRID_BARS)
    i1 = min(len(bars), max(i for i, m in enumerate(bars) if m["t0"] < t1) + GRID_BARS + 1)
    out = []
    for m in bars[i0:i1]:
        over = [s for s in runs if s["m0"] < m["t1"] - OVERLAP_S and s["m1"] > m["t0"] + OVERLAP_S]
        if over:
            voice = role(over[0]["record"], outgoing, incoming) + (
                "" if over[0]["confidence"] == "sure" else " (probable)"
            )
        else:
            voice = (
                "sung, not attributed" if m["present"]["vocals"] and m["sung"] >= 0.5 else "silence"
            )
        block = [b for b in blocks if b["t0"] - 0.05 <= m["t0"] < b["t1"] - 0.05]
        read = block[0]["reading"] if block else "?"
        chords = role(read, outgoing, incoming) if read in records else read
        out.append(
            dict(
                t=m["t0"],
                length=round(m["t1"] - m["t0"], 2),
                voice=voice,
                chords=chords,
                chord_read=m["chord"],
                drums="present" if m["present"]["drums"] else "silence",
                bass="present" if m["present"]["bass"] else "silence",
                levels_dB={k: m["levels"][k] for k in ("vocals", "drums", "bass", "other")},
                words=m["words"],
            )
        )
    return out


def main(folder, grid_table):
    M = Medley(folder)
    G = M.read(grid_table)
    bars = G["bars"]
    runs = M.read("lyrics_map.json")["runs"]
    blocks = M.read("chord_blocks.json")["blocks"]
    segments = M.segments(M.name)
    bar_t = np.array([m["t0"] for m in bars])
    drums = np.array([m["levels"]["drums"] for m in bars])
    out = []
    for s1, s2 in zip(runs[:-1], runs[1:]):
        if s1["record"] == s2["record"]:
            continue
        j = instants(s1, s2, segments, bar_t, drums, G["loud_level_p95"]["drums"])
        j["length_s"] = round(j["recognised"] - j["leaving"], 1)
        j["ownership_grid"] = ownership_grid(
            bars,
            runs,
            blocks,
            M.records,
            j["leaving"],
            j["recognised"],
            j["outgoing"],
            j["incoming"],
        )
        out.append(j)
        print(
            {k: v for k, v in j.items() if k != "ownership_grid"},
            f"grid: {len(j['ownership_grid'])} bars",
        )
    M.write(dict(junctions=out), "junctions.json")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
