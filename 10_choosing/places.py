"""Where to enter B and where to leave A. No sound is produced, nothing is listened to.

Arrival in B: the last bar start of B's intro that falls on a vocal silence, before the first sung note, at most 10 s into B;
              otherwise B's first beat (never skip B's start).
Exit of A:    the end of a sung phrase (after 40 s, with 40 s of song left), leaving at the first bar start where the voice is silent
              (≤ −40 dB over 40 ms); never within ±1 s of a passage marked never to cut; no word of A cut; the bars around it regular (±10 %).
Order:        first the exits where A's voice stays silent ≥ 8.5 s (an 8 s crossfade there cuts no phrase of A), then the others;
              in each group the longest pause first, then the earliest.
"""

import numpy as np

from audio import SR, level_between, level_db

ARRIVAL_MAX_S = 10.0  # arrive within B's first 10 s
VOICE_SILENT_AT_ARRIVAL_DB = -35.0  # B's voice at the arrival bar start, over [t − 0.2, t + 0.02]
EXIT_MIN_TIME_S = 40.0  # an exit after A's first 40 s ...
EXIT_MIN_LEFT_S = 40.0  # ... with 40 s of A after it
EXIT_VOICE_SILENT_DB = -40.0  # A's voice over the 40 ms before the exit
EXITS_PER_THIRD = 4  # at most 4 candidates per third of A, longest pause first
REPLAYED_MARGIN_S = 1.0  # never within ±1 s of a passage marked never to cut
REGULAR_BAR_TOLERANCE = 0.10  # the 9 bars around the exit within 10 % of the median bar
CROSSFADE_PAUSE_S = 8.5  # an 8 s crossfade must not cut a phrase of A
ZONE_UNITS = 8  # the interlude zone is 8 units of 2 bars
WORD_MARGIN_S = 0.02  # a word "overlaps" t if it starts before t − 20 ms and ends after t + 20 ms


# ---- B's start and the arrival


def describe_b_start(B):
    """B's first beat, bar, unit (2 bars), first sung note, and the bar starts of the intro where a hand-over can happen."""
    T0 = float(B.downbeats[0])
    bar = 240.0 / B.tempo
    unit = 2 * bar
    P = B.downbeats
    v = B.stems["vocals"].mean(1)
    va = B.voice_active
    iv = int(np.argmax(va)) if va.any() else len(va)
    tv = iv * 0.05
    handovers = [
        float(u)
        for u in P
        if T0 + 0.5 <= u <= tv - 0.3
        and level_between(v, u - 0.2, u + 0.02) <= VOICE_SILENT_AT_ARRIVAL_DB
    ]
    return dict(
        title=B.title,
        tempo=round(B.tempo, 1),
        first_beat_s=round(T0, 2),
        bar_s=round(bar, 3),
        unit_s=round(unit, 2),
        first_voice_s=round(tv, 2),
        bars_before_voice=round((tv - T0) / bar, 1),
        possible_handovers_s=[round(u, 2) for u in handovers],
    )


def arrival_in_b(b_start):
    """The last possible hand-over of the intro, at most 10 s in and before the first voice; else B's first beat."""
    ps = [
        u
        for u in (b_start.get("possible_handovers_s") or [])
        if u <= ARRIVAL_MAX_S and u < b_start["first_voice_s"]
    ]
    if ps:
        return (
            max(ps),
            "last bar start of B's intro on a vocal silence, before the first voice, at most 10 s in",
        )
    return (
        b_start["first_beat_s"],
        "B's first beat (the voice comes in too early for a hand-over in the intro)",
    )


def zone_options(b_start, t, n=ZONE_UNITS):
    """The [n, qS] to try in order; qS = the quarter-beat of the zone grid where B's first beat falls.
    An arrival given by hand less than 50 ms before B's first beat counts as that first beat."""
    f = (t - b_start["first_beat_s"]) / b_start["unit_s"]
    if -0.05 <= t - b_start["first_beat_s"] < 0:
        f = 0.0
    k0 = max(0, int(f - 0.5))
    return [
        [n, 4 * (n - k)]
        for k in dict.fromkeys([k0, max(0, k0 - 1), k0 + 1])
        if 0 <= f - k <= 2.2 and k <= 4
    ]


# ---- A's exits


def voice_resume_after(A, tA):
    """When A's voice sings again after tA (50 ms grid). If tA falls inside a phrase, the end of that phrase is passed first."""
    va = A.voice_active
    i = int(np.ceil(tA / 0.05))
    while i < len(va) and va[i]:
        i += 1
    while i < len(va) and not va[i]:
        i += 1
    return i * 0.05 if i < len(va) else float(A.duration)


def phrase_end_exits(A, replayed=()):
    """Every end of a sung phrase after 40 s (with 40 s of A after it); leave at the first bar start before the voice
    resumes where the voice is silent (≤ −40 dB over 40 ms), never in a passage marked never to cut. At most 4 per third of A, longest pause first.
    """
    dur = A.duration
    va = A.voice_active.astype(int)
    on = np.flatnonzero(np.diff(va) == 1) + 1
    off = np.flatnonzero(np.diff(va) == -1) + 1
    vA = A.stems["vocals"].mean(1)
    found = []
    for o in off:
        e = o * 0.05
        nx = (on[on > o][0] * 0.05) if (on > o).any() else dur
        pause = nx - e
        if e < EXIT_MIN_TIME_S:
            continue
        starts = [
            float(u)
            for u in A.downbeats
            if e + 0.05 < u < nx - 0.05
            and u + EXIT_MIN_LEFT_S <= dur
            and not any(
                p0 - REPLAYED_MARGIN_S <= u <= p1 + REPLAYED_MARGIN_S for p0, p1 in replayed
            )
            and level_db(vA[int((u - 0.04) * SR) : int(u * SR)]) <= EXIT_VOICE_SILENT_DB
        ]
        if not starts:
            continue
        kind = "section" if pause >= 4 else "phrase" if pause >= 2 else "short phrase end"
        found.append(
            dict(
                name=f"exit at {e:.1f} s ({kind}, voice resumes at {nx:.1f} s, leaves at {starts[0]:.2f} s)",
                voice_end_s=round(e, 2),
                voice_resume_s=round(float(nx), 2),
                pause_s=round(float(pause), 2),
                exit_s=starts[0],
                kind=f"end of a sung phrase, voice silent at the exit (≤ −40 dB), {pause:.1f} s without voice",
                third=["start", "middle", "end"][min(2, int(3 * e / dur))],
            )
        )
    return {
        t: sorted([d for d in found if d["third"] == t], key=lambda d: -d["pause_s"])[
            :EXITS_PER_THIRD
        ]
        for t in ("start", "middle", "end")
    }


def bridge_end_exit(A, replayed=()):
    """The end of A's bridge is one more exit when the voice is off there and it is not in a passage marked never to cut."""
    be = A.bridge_end
    if not be or not be.get("voice_off"):
        return None
    t = float(be["downbeat_s"])
    rv = voice_resume_after(A, t)
    if any(p0 - REPLAYED_MARGIN_S <= t <= p1 + REPLAYED_MARGIN_S for p0, p1 in replayed):
        return None
    return dict(
        name=f"bridge end at {t:.2f} s",
        voice_end_s=t,
        voice_resume_s=rv,
        pause_s=rv - t,
        exit_s=t,
        kind="end of the bridge",
        third="end",
    )


def words_at(words, t):
    """The timestamped words that overlap t."""
    return [w for w in (words or []) if w[0] < t - WORD_MARGIN_S and w[1] > t + WORD_MARGIN_S]


def annotate_exit(A, d):
    """Measure the three filters on one candidate: pause after the exit, words cut, passage marked never to cut, regular bars."""
    replayed = A.replayed or []
    d["pause_after_exit_s"] = round(float(d["voice_resume_s"] - d["exit_s"]), 2)
    d["words_of_a_cut"] = [w[2] for w in words_at(A.words, d["exit_s"])]
    d["in_replayed_passage"] = any(
        p0 - REPLAYED_MARGIN_S <= d["exit_s"] <= p1 + REPLAYED_MARGIN_S for p0, p1 in replayed
    )
    P = A.downbeats
    i = int(np.argmin(np.abs(P - d["exit_s"])))
    m = np.diff(P[max(0, i - 4) : i + 5]) / np.median(np.diff(P))
    d["regular_bars"] = bool(np.all(np.abs(m - 1) <= REGULAR_BAR_TOLERANCE))
    return d


def keeps(d):
    return not d["words_of_a_cut"] and not d["in_replayed_passage"] and d["regular_bars"]


def order_key(d):
    """Crossfade-safe pauses (≥ 8.5 s) first, then the longest pause, then the earliest exit."""
    return (d["pause_after_exit_s"] < CROSSFADE_PAUSE_S, -d["pause_after_exit_s"], d["exit_s"])


def ranked_exits(A, with_bridge_end=True):
    """All exits that pass the filters, in the order they are tried. The bridge end is appended last before sorting."""
    replayed = A.replayed or []
    C = [d for t in ("start", "middle", "end") for d in phrase_end_exits(A, replayed)[t]]
    if with_bridge_end:
        be = bridge_end_exit(A, replayed)
        if be:
            C.append(be)
    C = [annotate_exit(A, d) for d in C]
    kept = [d for d in C if keeps(d)]
    kept.sort(key=order_key)
    return kept, len(kept)
