"""The map of the medley by its lyrics: which record each sung passage comes from, at what tempo and at what pitch.

  1. local alignments of the medley's words in the words of each record (threshold "which song" of calibrate.py);
  2. when two records claim the same words of the medley, the best score wins and the other becomes a "second candidate";
  3. for each kept run: the tempo ratio (robust slope between the times of the same words), the transposition (median pitch
     gap of the same words), the melody agreement (share of the words within 1 semitone of the transposition) and its negative
     control (the record's pitches drawn at random among the words of the run);
  4. another possible place in the record (a repeated chorus): the best score once the place found is masked.
Confidence: "sure" = score above the "which place" threshold and melody above its control by 0.25; "probable" = lyrics alone
above the "which song" threshold.

    python lyrics_map.py <medley folder> [voice|mix]      →  analysis/lyrics_map.json   (lyrics_map_mix.json for the mix transcription)
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    Medley,
    all_alignments,
    smith_waterman,
    theil_sen,
    trusted_pitch,
    word_pitch,
)  # noqa

# ---- settings
MELODY_MARGIN = 0.25  # the melody agreement must beat its negative control by 0.25
# fewer words with a trusted pitch on both sides: no transposition, no melody check
MIN_PITCHED_WORDS = 6
MIN_DISTINCT_WORDS = 4  # a run with fewer distinct words is set aside ("dropped")
CONTROL_DRAWS = 200  # random draws of the negative control
SEED = 102  # numpy default_rng seed of those draws
# the place is ambiguous if another place of the record scores at least 80 % of the best
AMBIGUOUS_SHARE = 0.8
FIRST_WORDS = 3  # words of each run kept in the table, to recognise it


def describe_run(al, WC, WO, a, b, pitch_medley, pitch_record, rng):
    """Everything measured on one alignment of the medley (words WC) with one record (words WO)."""
    pairs = al["pairs"]
    tm = np.array([WC[i][1] for i, _ in pairs])
    to = np.array([WO[j][1] for _, j in pairs])
    p, _ = theil_sen(to, tm)  # t_medley = p · t_record + q
    hm = [word_pitch(*pitch_medley, WC[i][1], WC[i][2]) for i, _ in pairs]
    ho = [word_pitch(*pitch_record, WO[j][1], WO[j][2]) for _, j in pairs]
    d = np.array([x - y for x, y in zip(hm, ho) if x is not None and y is not None])
    if len(d) >= MIN_PITCHED_WORDS:
        transposition = float(np.round(np.median(d)))
        agreement = float(np.mean(np.abs(d - np.median(d)) <= 1.0))
        hm2 = np.array([x for x, y in zip(hm, ho) if x is not None and y is not None])
        ho2 = np.array([y for x, y in zip(hm, ho) if x is not None and y is not None])
        control = []
        for _ in range(CONTROL_DRAWS):  # what the agreement is worth by chance on these very words
            dd = hm2 - rng.permutation(ho2)
            control.append(np.mean(np.abs(dd - np.median(dd)) <= 1.0))
        control = float(np.mean(control))
        rest = float(np.median(d) - transposition)
    else:
        transposition = agreement = control = rest = None
    # another possible place in the record, once the place found is masked
    b2 = list(b)
    for j in range(al["j0"], al["j1"]):
        b2[j] = "\x00"
    s2, pairs2, _, _, _, _ = smith_waterman(a[al["i0"] : al["i1"]], b2)
    return dict(
        score=al["score"],
        words=len(pairs),
        i0=al["i0"],
        i1=al["i1"],
        m0=float(WC[pairs[0][0]][1]),
        m1=float(WC[pairs[-1][0]][2]),
        r0=float(WO[pairs[0][1]][1]),
        r1=float(WO[pairs[-1][1]][2]),
        tempo_ratio=round(1 / p, 3) if p == p and p > 0 else None,
        transposition=transposition,
        rest_cents=round(100 * rest, 0) if rest is not None else None,
        melody_agreement=round(agreement, 2) if agreement is not None else None,
        melody_control=round(control, 2) if control is not None else None,
        pitched_words=int(len(d)),
        other_place=(
            dict(score=float(s2), r0=float(WO[pairs2[0][1]][1]), r1=float(WO[pairs2[-1][1]][2]))
            if pairs2
            else None
        ),
        first_words=" ".join(WC[i][4] for i, _ in pairs[:FIRST_WORDS]),
        word_times=[[float(WC[i][1]), float(WO[j][1])] for i, j in pairs],
    )


def settle_conflicts(runs):
    """Two records on the same words of the medley: the best score wins, the other is noted as a second candidate."""
    runs.sort(key=lambda s: -s["score"])
    kept = []
    for s in runs:
        conflict = [g for g in kept if not (s["i1"] <= g["i0"] or s["i0"] >= g["i1"])]
        if conflict:
            overlap = sum(min(s["i1"], g["i1"]) - max(s["i0"], g["i0"]) for g in conflict) / (
                s["i1"] - s["i0"]
            )
            if overlap > 0.5:
                for g in conflict:
                    g.setdefault("second_candidates", []).append(
                        dict(record=s["record"], score=s["score"], r0=s["r0"], r1=s["r1"])
                    )
                continue
        kept.append(s)
    kept.sort(key=lambda s: s["m0"])
    return kept


def main(folder, source="voice"):
    M = Medley(folder)
    cal = M.read("calibration_words.json")
    which_song = cal["threshold_which_song"]
    which_place = cal["threshold_which_place"]
    rng = np.random.default_rng(SEED)
    WC = M.words(M.name, source)
    a = [w[0] for w in WC]
    PC = M.descriptors(M.name)
    pitch_medley = trusted_pitch(PC)
    runs = []
    dropped = []
    for record in M.records:
        WO = M.words(record, "voice")
        b = [w[0] for w in WO]
        pitch_record = trusted_pitch(M.descriptors(record))
        for al in all_alignments(a, b, which_song):
            pairs = al["pairs"]
            if len({a[i] for i, _ in pairs}) < MIN_DISTINCT_WORDS:
                dropped.append(
                    dict(
                        record=record,
                        score=al["score"],
                        words=len(pairs),
                        m0=float(WC[pairs[0][0]][1]),
                        m1=float(WC[pairs[-1][0]][2]),
                        reason="fewer than 4 distinct words",
                        first_words=" ".join(WC[i][4] for i, _ in pairs[:FIRST_WORDS]),
                    )
                )
                continue
            runs.append(
                dict(
                    record=record, **describe_run(al, WC, WO, a, b, pitch_medley, pitch_record, rng)
                )
            )
    kept = settle_conflicts(runs)
    for s in kept:
        melody_ok = (
            s["melody_agreement"] is not None
            and (s["melody_agreement"] - s["melody_control"]) >= MELODY_MARGIN
        )
        place_ok = s["score"] >= which_place[s["record"]]
        ambiguous = (
            s["other_place"] is not None
            and s["other_place"]["score"] >= AMBIGUOUS_SHARE * s["score"]
        )
        s["melody_confirms"] = bool(melody_ok)
        s["place_ambiguous"] = bool(ambiguous or not place_ok)
        s["confidence"] = "sure" if (place_ok and melody_ok) else "probable"
        s["margin_over_second"] = round(
            s["score"]
            - max([c["score"] for c in s.get("second_candidates", [])] + [which_song - 2]),
            1,
        )
    M.write(
        dict(
            medley=M.name,
            transcription=source,
            medley_words=len(a),
            duration=float(PC["duration"]),
            threshold_which_song=which_song,
            threshold_which_place=which_place,
            melody_margin=MELODY_MARGIN,
            runs=kept,
            dropped=dropped,
        ),
        f"lyrics_map{'' if source == 'voice' else '_' + source}.json",
    )
    print(
        f"{M.name} ({source}): {len(a)} words, {len(kept)} runs kept, {len(dropped)} dropped (too few distinct words)"
    )
    print(
        " medley (s)       record                record (s)       score words tempo  transp. melody(control)  confidence  place"
    )
    for s in kept:
        mel = (
            f"{s['melody_agreement']:.2f}({s['melody_control']:.2f})"
            if s["melody_agreement"] is not None
            else "   -      "
        )
        tr = f"{s['transposition']:+.0f}" if s["transposition"] is not None else " -"
        print(
            f" {s['m0']:6.1f}-{s['m1']:6.1f}  {s['record']:20s}  {s['r0']:6.1f}-{s['r1']:6.1f}  {s['score']:5.0f} {s['words']:4d} {str(s['tempo_ratio']):6s} {tr:>4s}   {mel:12s}  "
            f"{s['confidence']:9s} {'ambiguous' if s['place_ambiguous'] else 'clear'}"
        )


if __name__ == "__main__":
    main(sys.argv[1], *(sys.argv[2:3]))
