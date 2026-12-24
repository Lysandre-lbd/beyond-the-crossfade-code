"""The concert drummer on one song: a recorded drum kit laid over the song, played by rules. No generative model.

The rules (1 follow the song's drums, 2 skip the bass leak, 3 accent the known lines, 4 change with the song, 5 liberties by
degree, then the balance) are described in the README; the sections below keep its numbering. Called by run_song.py.
"""

import random
import sys
from pathlib import Path

import librosa
import numpy as np
import scipy.signal as sg

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "10_choosing")]
from audio import SR  # noqa
from balance import drums_over_voice, presence_shelf, rms_db, sung_windows  # noqa
from hits import FAMILY  # noqa

# ---- settings
LEAD_S = 0.08  # an excerpt starts 80 ms before its first bar, so that a stroke placed just before the downbeat is whole
# 1. following the song's drums
ATTACK_WINDOW_S = 0.1  # the stroke of a hit is looked for in its first 100 ms...
ATTACK_SHARE = 0.5  # ... where the stem first reaches half of its peak: the detector's time is the dip before the stroke
QUIET_BELOW_LOUDEST_DB = 20  # hits more than 20 dB under the loudest of their family are not played (ghosts of the separation)
# each sample follows the level of its hit against the median of its family, within these bounds
HIT_GAIN_RANGE_DB = (-8, 3)
SECOND_SAMPLE_GAIN_DB = -3.0  # the hi-hat of a kick+hat or snare+hat attack
# 2. the bass leak
LEAK_LOW_SHARE = 0.8  # a "kick" with more than 80 % of low end...
LEAK_MID_SHARE = 0.05  # ... and less than 5 % of mid is the bass guitar or synth bass that leaked into the drum stem
LEAK_HAT_HIGH_SHARE = 0.04  # if it still has this share of treble, its hi-hat alone is played
# 3. accents on known lines
LINES_BEFORE_START_S = 1.0  # known lines are taken from 1 s before the excerpt...
LINES_BEFORE_END_S = 0.5  # ... to 0.5 s before its end
VOICE_ONSET_HOP = 256
VOICE_ONSET_DELTA = 0.1
VOICE_ONSET_WAIT = 8  # syllable attacks on the vocal stem
# a syllable counts if the voice, from 50 ms before to 200 ms after it (in samples)...
SYLLABLE_WINDOW = (2205, 8820)
SYLLABLE_BELOW_VOICE_DB = 12  # ... is within 12 dB of its level over the excerpt
LINE_SPAN_S = (-0.15, 4.0)  # the syllables of a line: from 0.15 s before its start to 4 s after
ACCENTS_PER_LINE = 3  # the three strongest syllables of each line
# an accent is played only if the syllable is within 40 ms of a sixteenth
ACCENT_GRID_TOLERANCE_S = 0.04
ACCENT_MIN_GAP_S = 0.2  # never two accents closer than this
# 4. the drummer that changes with the song
ACTIVITY_HOP_S = 0.05  # the voice is read every 50 ms...
ACTIVITY_WINDOW_HOPS = 4  # ... on 200 ms windows
SILENT_BELOW_VOICE_DB = 15  # silent = more than 15 dB under the voice level of the excerpt
LOUDER_WHEN_SILENT_DB = 5.0  # the followed hits are 5 dB louder when the voice is silent...
LOUDER_AFTER_S = 0.4  # ... for at least 0.4 s
LOUDER_SMOOTHING_S = 0.15  # one-pole smoothing of that gain
# the build-up before the first chorus lasts 2 to 4 bars: the voiceless bars (voice active < 50 %)
BUILD_UP_BARS = (2, 4)
BUILD_UP_GAIN_DB = (-4, 6)  # gain ramp over the build-up
# kick on every beat, then snare on the off-beats, then snare on every half beat
BUILD_UP_STROKE_DB = -3.0
# after the double stroke on the chorus, the +6 dB fall back to 0 over one bar
CHORUS_LANDING_BARS = 1
OPEN_HAT_DB = -8.0  # open hi-hat on every beat of a chorus
CHORUS_LABELS = ("chorus",)  # section labels (all-in-one names)
RIM_LABELS = ("verse", "pre-chorus")  # sections that get rim clicks at degree 2 and above
# 5. the degrees of liberty
# one beat of a break, in sixteenths (S snare, K kick, R rim, . rest)
VOCABULARY = ["SSSS", "S.SS", "SS.S", "KSSK", "S.SK", "RRSS", "K.SS", "SSKS"]
SEED_SUFFIX = " originalité"  # the breaks are drawn with random.Random(<song id> + this suffix): a rerun draws the same breaks
BREAK_GAIN_DB = (-8.0, 0.0)  # a break before a section change grows from −8 to 0 dB
ROLL_GAIN_DB = (-10.0, 0.0)  # a roll (snare on every sixteenth) grows from −10 to 0 dB
SMALL_BREAK_GAIN_DB = (-6.0, -1.0)  # breaks in the voice's silences and periodic breaks
GHOST_DB = -12.0
# degree 1: ghost notes on the snare edge in the voice's silences, on 7 sixteenths in 10
GHOST_SKIP = 0.3
RIM_DB = -6.0  # degree 2+: rim click on every off-beat of a verse
# degree 2: a one-beat break every 4 bars; degree 3: a two-beat break every 2 bars
PERIODIC_EVERY_BARS = {2: 4, 3: 2}
# a periodic break is never this close (in bars) to a section change, which has its own break
PERIODIC_CLEAR_BARS = {2: 1.5, 3: 2.5}
DOUBLED_KICK_PROBABILITY = 1 / 3
DOUBLED_KICK_DB = -4.0  # degree 3: one kick in three doubled a sixteenth earlier
DEGREE_3_GAIN_DB = 1.5  # degree 3: the whole drummer 1.5 dB louder
RETAINED_DEGREE = 2  # the degree rendered by default (the rule that keeps it is in the README)
# the balance
# the added kit starts 6 dB over the song's drums and may come down to 4 dB
ADDED_OVER_ORIGINAL_DB = (6.0, 4.0)
# the voice is raised by steps, up to +6 dB (plus the presence shelf of balance.py)
VOICE_GAIN_MAX_DB = 6.0
BALANCE_STEP_DB = 0.5
# target: drums (song + added) at least 2 dB under the voice on the worst sung 3 s, or as in the song itself if lower
DRUMS_UNDER_VOICE_DB = -2.0
# the level of the added kit is matched where the song's drums play (above −50 dB)...
DRUMS_PLAYING_DB = -50
DRUMS_PLAYING_SHARE = 0.2  # ... if they play more than 20 % of the excerpt


class Scene:
    """One excerpt of a song, in its own time (0 = start of the excerpt)."""

    def __init__(self, song, start_s, end_s, boundaries, first_label):
        """boundaries: [(time in the song, label of the section that starts there)]; first_label: the section the excerpt starts in."""
        self.song_id = song.id
        self.t0, self.t1 = start_s - LEAD_S, end_s - LEAD_S
        self.i0 = int(self.t0 * SR)
        self.n = int((self.t1 - self.t0) * SR)
        self.stems = {k: v[self.i0 : self.i0 + self.n] for k, v in song.stems.items()}
        t0, t1 = self.t0, self.t1
        self.beats = np.array([float(v - t0) for v in song.beats if t0 - 2 <= v <= t1 + 2])
        self.downbeats = np.array(
            [float(v - t0) for v in song.downbeats if t0 - 0.05 <= v <= t1 + 0.05]
        )
        self.sixteenths = np.array(
            sorted(
                {
                    float(a + k * (b - a) / 4)
                    for a, b in zip(self.beats[:-1], self.beats[1:])
                    for k in range(4)
                }
            )
        )
        if not boundaries:
            raise ValueError("the drummer needs at least one section change in the excerpt")
        # section changes fall on bar starts
        self.boundaries = [(self.nearest_downbeat(t - t0), label) for t, label in boundaries]
        ends = [b[0] for b in self.boundaries[1:]] + [self.n / SR]
        self.sections = [(0.0, self.boundaries[0][0], first_label)] + [
            (t, end, label) for (t, label), end in zip(self.boundaries, ends)
        ]
        self.beat_s = float(np.median(np.diff(self.beats)))
        self.bar_s = float(np.median(np.diff(self.downbeats)))
        self.time = np.arange(self.n) / SR

    def nearest_downbeat(self, t):
        return float(self.downbeats[int(np.argmin(np.abs(self.downbeats - t)))])

    def duration(self):
        return self.n / SR


def whole_song_scene(song, segments):
    """The whole song, from its first to its last bar start, with the sections of all-in-one.
    segments: the "segments" list of sections.json ({"start", "end", "label"})."""
    t0, t1 = float(song.downbeats[0]), float(song.downbeats[-1])
    boundaries = [
        (float(x["start"]), x["label"])
        for x in segments
        if t0 + 2 < x["start"] < t1 - 2 and x["label"] not in ("start", "end")
    ]
    before = [x for x in segments if x["start"] <= t0 + 0.5]
    return Scene(song, t0, t1, boundaries, before[-1]["label"] if before else "start")


# ---- 1 and 2: follow the song's drums, without the bass leak


def hits_to_play(scene, hits, drum_stem):
    """Choose what the drummer plays for each hit of the song: its family sample, plus a hi-hat for a double attack; nothing or a
    hi-hat alone for a bass leak. Each kept hit gets "at" (the time of its stroke, in the excerpt) and "plays" (the samples).
    """
    level = np.abs(drum_stem.mean(1))
    t0, t1 = scene.t0, scene.t1
    hits = [dict(h) for h in hits if t0 - 0.02 <= h["t"] < t1 - 0.05 and h["kind"] in FAMILY]
    loudest = {}
    for h in hits:
        seg = level[h["sample"] : h["sample"] + int(ATTACK_WINDOW_S * SR)]
        fam = FAMILY[h["kind"]]
        h["at"] = (h["sample"] + int(np.argmax(seg >= ATTACK_SHARE * seg.max()))) / SR - t0
        low, mid, high = h["band_shares"]
        h["plays"] = [fam] + (["H"] if h["kind"] in ("KH", "SH") else [])
        if fam == "K" and low > LEAK_LOW_SHARE and mid < LEAK_MID_SHARE:  # the bass, not a kick
            h["plays"] = ["H"] if high >= LEAK_HAT_HIGH_SHARE else []
        if h["plays"] and h["plays"][0] == fam:
            loudest[fam] = max(loudest.get(fam, -99), h["peak_db"])
    return [
        h
        for h in hits
        if h["plays"]
        and (
            h["plays"][0] != FAMILY[h["kind"]]
            or h["peak_db"] >= loudest[FAMILY[h["kind"]]] - QUIET_BELOW_LOUDEST_DB
        )
    ]


def lay_followed_hits(scene, played, follow_kit):
    """One kit sample per hit, samples taken in turn. Returns (the layer, the times of the kicks)."""
    n = scene.n
    layer = np.zeros((n, 2), np.float32)
    turn = {c: 0 for c in follow_kit}
    kicks = []
    median = {
        c: float(
            np.median(
                [h["peak_db"] for h in played if FAMILY[h["kind"]] == c and h["plays"][0] == c]
                or [0]
            )
        )
        for c in "KSH"
    }
    for h in played:
        fam = FAMILY[h["kind"]]
        for c in h["plays"]:
            _, y = follow_kit[c][turn[c] % len(follow_kit[c])]
            turn[c] += 1
            gain = (
                float(np.clip(h["peak_db"] - median[fam], *HIT_GAIN_RANGE_DB))
                if c == fam
                else SECOND_SAMPLE_GAIN_DB
            )
            i = int(round(h["at"] * SR))
            if 0 <= i < n:
                y = y[: n - i] * 10 ** (gain / 20)
                layer[i : i + len(y)] += y
            if c == "K":
                kicks.append(h["at"])
    return layer, kicks


# ---- 3: accents on the lines everybody knows


def add_line_accents(scene, layer, line_times, snare):
    """line_times: start times (in the song) of the known lines. A snare on the three strongest syllables of each line, when the syllable
    falls on a sixteenth. Added into the layer; returns the accent times."""
    n = scene.n
    t0, t1 = scene.t0, scene.t1
    grid = scene.sixteenths
    lines = sorted(
        float(t) for t in line_times if t0 - LINES_BEFORE_START_S <= t < t1 - LINES_BEFORE_END_S
    )
    voice = scene.stems["vocals"].mean(1)
    hop = VOICE_ONSET_HOP
    voice_level = rms_db(voice)
    before, after = SYLLABLE_WINDOW
    strength = librosa.onset.onset_strength(y=voice, sr=SR, hop_length=hop)
    onsets = librosa.onset.onset_detect(
        onset_envelope=strength,
        sr=SR,
        hop_length=hop,
        backtrack=False,
        units="frames",
        delta=VOICE_ONSET_DELTA,
        wait=VOICE_ONSET_WAIT,
    )
    syllables = [
        (o * hop / SR, float(strength[o]))
        for o in onsets
        if rms_db(voice[max(0, o * hop - before) : o * hop + after])
        > voice_level - SYLLABLE_BELOW_VOICE_DB
    ]
    accents = []
    for line in lines:
        placed = 0
        in_line = [
            (t, e)
            for t, e in syllables
            if line - t0 + LINE_SPAN_S[0] <= t < line - t0 + LINE_SPAN_S[1]
        ]
        for t, _ in sorted(in_line, key=lambda v: -v[1]):  # strongest syllable first
            if placed >= ACCENTS_PER_LINE:
                break
            on_grid = float(grid[int(np.argmin(np.abs(grid - t)))])
            if abs(on_grid - t) > ACCENT_GRID_TOLERANCE_S or any(
                abs(on_grid - u) < ACCENT_MIN_GAP_S for u in accents
            ):
                continue
            _, y = snare[len(accents) % 2]
            i = int(round(on_grid * SR))
            y = y[: n - i]
            layer[i : i + len(y)] += y
            accents.append(on_grid)
            placed += 1
    return accents


# ---- 4: where the voice is silent


def voice_silences(scene):
    """Returns (active: one flag per 50 ms; louder_db: the gain curve "+5 dB when the voice has been silent for 0.4 s", per sample;
    gaps: the silences of at least one beat, [(start, end)])."""
    n = scene.n
    voice = scene.stems["vocals"].mean(1)
    h = int(ACTIVITY_HOP_S * SR)
    voice_level = rms_db(voice)
    active = np.array(
        [
            rms_db(voice[i : i + ACTIVITY_WINDOW_HOPS * h]) > voice_level - SILENT_BELOW_VOICE_DB
            for i in range(0, n, h)
        ]
    )
    boost = np.zeros(len(active))
    run = 0
    gaps = []
    start = None
    for i, a in enumerate(active):
        run = 0 if a else run + 1
        boost[i] = LOUDER_WHEN_SILENT_DB if run * ACTIVITY_HOP_S >= LOUDER_AFTER_S else 0.0
        if not a and start is None:
            start = i * ACTIVITY_HOP_S
        if a and start is not None:
            gaps.append((start, i * ACTIVITY_HOP_S))
            start = None
    if start is not None:
        gaps.append((start, n / SR))
    gaps = [(a, b) for a, b in gaps if b - a >= scene.beat_s]
    louder = np.repeat(boost, h)[:n]
    louder = np.pad(louder, (0, n - len(louder)), mode="edge")
    k = np.exp(-1 / (LOUDER_SMOOTHING_S * SR))
    louder = sg.lfilter([1 - k], [1, -k], louder)
    return active, louder, gaps


# ---- the strokes the drummer adds on its own


class Player:
    """Lays single strokes, breaks, rolls and ghost notes on the sixteenth grid of a scene."""

    def __init__(self, scene, samples):
        self.scene, self.samples = scene, samples

    def empty(self):
        return np.zeros((self.scene.n, 2), np.float32)

    def stroke(self, buf, t, kind, gain_db, turn=0):
        n = self.scene.n
        i = int(round(t * SR))
        if 0 <= i < n:
            y = self.samples[kind][turn % 2][1][: n - i] * 10 ** (gain_db / 20)
            buf[i : i + len(y)] += y

    def slots(self, a, b):
        """The sixteenths between a and b."""
        return [float(v) for v in self.scene.sixteenths if a - 0.01 <= v < b - 0.02]

    def fill(self, buf, a, b, rng, gain=BREAK_GAIN_DB):
        """A break: sixteenths drawn beat by beat from the vocabulary, growing louder."""
        slots = self.slots(a, b)
        word = ""
        while len(word) < len(slots):
            word += rng.choice(VOCABULARY)
        for q, (t, c) in enumerate(zip(slots, word)):
            if c != ".":
                self.stroke(
                    buf, t, c, gain[0] + (gain[1] - gain[0]) * q / max(1, len(slots) - 1), q
                )

    def roll(self, buf, a, b, thirty_seconds=False, gain=ROLL_GAIN_DB):
        """A roll: snare on every sixteenth (or thirty-second), growing louder."""
        slots = self.slots(a, b)
        if thirty_seconds:
            slots = sorted(slots + [(u + v) / 2 for u, v in zip(slots, slots[1:] + [b])])
        for q, t in enumerate(slots):
            self.stroke(
                buf,
                t,
                "s" if q % 2 else "S",
                gain[0] + (gain[1] - gain[0]) * q / max(1, len(slots) - 1),
                q,
            )

    def ghosts(self, buf, a, b, rng):
        """Ghost notes: soft snare-edge strokes on about 70 % of the sixteenths."""
        for q, t in enumerate(self.slots(a, b)):
            if rng.random() > GHOST_SKIP:
                self.stroke(buf, t, "E", GHOST_DB, q)


def chorus_entry(scene, player, active):
    """Degree 0 extras: the build-up on the voiceless bars before the first chorus, the double stroke on the chorus, the open hi-hat on
    every beat of the choruses. Returns (the strokes, the build-up gain curve, its mask, the gain falling back after the chorus entry,
    the time of the first chorus)."""
    beats, downs, time = scene.beats, scene.downbeats, scene.time
    choruses = [(a, b) for a, b, label in scene.sections if label in CHORUS_LABELS]
    # no chorus in the excerpt: the first section change
    target = choruses[0][0] if choruses else scene.boundaries[0][0]
    j = int(np.argmin(np.abs(downs - target)))
    buf = player.empty()
    bars = [float(downs[j - k]) for k in range(BUILD_UP_BARS[1], -1, -1) if j - k >= 0]
    voiceless = 0
    for k in range(len(bars) - 2, -1, -1):  # count the voiceless bars, going back from the chorus
        if (
            1.0
            - float(
                np.mean(active[int(bars[k] / ACTIVITY_HOP_S) : int(bars[k + 1] / ACTIVITY_HOP_S)])
            )
            > 0.5
        ):
            voiceless += 1
        else:
            break
    voiceless = min(max(BUILD_UP_BARS[0], voiceless), len(bars) - 1)
    for k in range(
        len(bars) - 1 - voiceless, len(bars) - 1
    ):  # denser bar after bar, no roll, no speeding up
        stage = 4 - (len(bars) - 1 - k)
        in_bar = [v for v in beats if bars[k] - 0.01 <= v < bars[k + 1] - 0.05]
        for q, t in enumerate(in_bar):
            nxt = in_bar[q + 1] if q + 1 < len(in_bar) else bars[k + 1]
            player.stroke(buf, t, "K", BUILD_UP_STROKE_DB, q)
            if stage >= 1 and q % 2 == 1:
                player.stroke(buf, t, "S", BUILD_UP_STROKE_DB, q)
            if stage >= 2:
                player.stroke(buf, (t + nxt) / 2, "S", BUILD_UP_STROKE_DB, q + 1)
    player.stroke(buf, target, "K", 0.0)
    player.stroke(buf, target, "S", 0.0)  # the double stroke on the first beat of the chorus
    for a, b in choruses:
        for q, t in enumerate([v for v in beats if a - 0.01 <= v < b - 0.3]):
            player.stroke(buf, t, "O", OPEN_HAT_DB, q)
    start = bars[len(bars) - 1 - voiceless]
    rising = (time >= start) & (time < target)
    lo, hi = BUILD_UP_GAIN_DB
    ramp = np.where(rising, lo + (hi - lo) * (time - start) / (target - start), 0.0)
    landing = np.where(
        (time >= target) & (time < target + CHORUS_LANDING_BARS * scene.bar_s),
        hi * (1 - (time - target) / scene.bar_s),
        0.0,
    )
    return buf, ramp, rising, landing, target


# ---- 5: the liberties


def liberties(scene, player, degree, gaps, kicks, first_chorus):
    """The strokes of one degree (1, 2 or 3) on top of degree 0, and a log of what was played.
    1  half-bar break and double stroke at each section change; ghost notes in the voice's silences
    2  one-bar break ending in a one-beat roll; a one-beat break every 4 bars; real breaks in the silences; rim clicks in the verses
    3  two bars before each change (break, roll, thirty-second roll); a two-beat break every 2 bars; silences end in a burst;
       one kick in three doubled"""
    rng = random.Random(f"{scene.song_id}{SEED_SUFFIX}")
    buf = player.empty()
    beat, bar = scene.beat_s, scene.bar_s
    log = dict(changes=[], silences=[], periodic=[], rim=0, doubled_kicks=0)
    for t, label in scene.boundaries:  # before each section change
        if degree == 1:
            player.fill(buf, t - bar / 2, t, rng)
        elif degree == 2:
            player.fill(buf, t - bar, t - beat, rng)
            player.roll(buf, t - beat, t)
        else:
            player.fill(buf, t - 2 * bar, t - bar, rng)
            player.roll(buf, t - bar, t - beat)
            player.roll(buf, t - beat, t, thirty_seconds=True, gain=(-6.0, 0.0))
        if abs(t - first_chorus) > 0.05:  # the first chorus already has its double stroke
            player.stroke(buf, t, "K", 0.0)
            player.stroke(buf, t, "S", 0.0)
        log["changes"].append(dict(t=round(t, 2), to=label))
    for a, b in gaps:  # in the voice's silences
        if (
            any(a < t <= b + 0.05 for t, _ in scene.boundaries) and b - a > bar
        ):  # a long silence across a change: one bar only
            b = min(b, a + bar)
        if degree == 1:
            player.ghosts(buf, a, b, rng)
        else:
            player.fill(buf, a, b, rng, gain=SMALL_BREAK_GAIN_DB)
            if degree == 3 and b - a >= 2 * beat:
                player.roll(buf, b - beat, b, thirty_seconds=True, gain=(-6.0, 0.0))
        log["silences"].append([round(a, 2), round(b, 2)])
    if degree >= 2:
        every = PERIODIC_EVERY_BARS[degree]
        length = beat if degree == 2 else 2 * beat
        for k, down in enumerate(scene.downbeats[1:]):  # a short break at the end of every few bars
            if (k + 1) % every == 0 and all(
                abs(down - t) > bar * PERIODIC_CLEAR_BARS[degree] for t, _ in scene.boundaries
            ):
                player.fill(buf, down - length, down, rng, gain=SMALL_BREAK_GAIN_DB)
                log["periodic"].append(round(float(down - length), 2))
        for a, b, label in scene.sections:  # rim click on every off-beat of a verse
            if label in RIM_LABELS:
                for q, (t, t2) in enumerate(zip(scene.beats[:-1], scene.beats[1:])):
                    if a - 0.01 <= t < b - 0.3:
                        player.stroke(buf, (t + t2) / 2, "R", RIM_DB, q)
                        log["rim"] += 1
    if degree == 3:
        sixteenth = float(np.median(np.diff(scene.sixteenths)))
        for t in kicks:
            if rng.random() < DOUBLED_KICK_PROBABILITY and t - sixteenth > 0:
                player.stroke(buf, t - sixteenth, "K", DOUBLED_KICK_DB, 1)
                log["doubled_kicks"] += 1
    return buf, log


# ---- the balance


def balance(scene, followed):
    """Voice forward, drums under the voice. Returns (gain that brings the followed layer to "song's drums + 6 dB", voice gain in dB,
    added kit over the song's drums in dB, the voice with its presence shelf)."""
    st = scene.stems
    windows = sung_windows(st["vocals"])
    playing = np.abs(st["drums"]).mean(1) > 10 ** (DRUMS_PLAYING_DB / 20)
    match_db = (
        rms_db(st["drums"][playing]) + ADDED_OVER_ORIGINAL_DB[0] - rms_db(followed[playing])
        if playing.mean() > DRUMS_PLAYING_SHARE
        else 0.0
    )
    _, worst_original, _ = drums_over_voice(st["drums"], st["vocals"], windows)
    target = min(worst_original, DRUMS_UNDER_VOICE_DB)
    voice = presence_shelf(st["vocals"])
    voice_db = 0.0
    added_db = ADDED_OVER_ORIGINAL_DB[0]
    while True:  # raise the voice first, then lower the added kit
        _, worst, _ = drums_over_voice(
            st["drums"] + followed * 10 ** ((match_db + added_db - ADDED_OVER_ORIGINAL_DB[0]) / 20),
            voice * 10 ** (voice_db / 20),
            windows,
        )
        if worst <= target:
            break
        if voice_db < VOICE_GAIN_MAX_DB:
            voice_db += BALANCE_STEP_DB
        elif added_db > ADDED_OVER_ORIGINAL_DB[1]:
            added_db -= BALANCE_STEP_DB
        else:
            break
    return match_db, voice_db, added_db, voice


# ---- the whole drummer


def play(scene, hits, drum_stem, follow_kit, extra_kit, line_times, degrees=(RETAINED_DEGREE,)):
    """The drummer on one scene.
      hits       the hit table with 100 ms peaks (hits.peaks_over_100ms)
      drum_stem  the whole drum stem of the song
      degrees    which degrees of liberty to render (0 to 3)
    Returns dict(layers={degree: the added kit, float32 (n, 2), at its level in the mix}, extras={degree: its own strokes before any gain},
                 voice=the voice of the mix, voice_db, added_db, gaps, accents, logs={degree: ...}).
    """
    played = hits_to_play(scene, hits, drum_stem)
    followed, kicks = lay_followed_hits(scene, played, follow_kit)
    accents = add_line_accents(scene, followed, line_times, extra_kit["S"])
    active, louder, gaps = voice_silences(scene)
    player = Player(scene, extra_kit)
    entry, ramp, rising, landing, first_chorus = chorus_entry(scene, player, active)
    match_db, voice_db, added_db, voice = balance(scene, followed)
    gain = 10 ** ((match_db + added_db - ADDED_OVER_ORIGINAL_DB[0]) / 20)
    # followed hits: louder in silences, never quieter in the build-up; build-up strokes: on the ramp
    env_followed = (
        10 ** ((louder + landing + np.where(rising, np.maximum(ramp, 0.0), 0.0)) / 20)
    ).astype(np.float32)[:, None]
    env_entry = (10 ** ((np.where(rising, ramp, louder) + landing) / 20)).astype(np.float32)[
        :, None
    ]
    degree_0 = followed * gain * env_followed + entry * gain * env_entry
    layers, extras, logs = {}, {}, {}
    for degree in degrees:
        if degree == 0:
            layers[0] = degree_0
            continue
        extras[degree], logs[degree] = liberties(scene, player, degree, gaps, kicks, first_chorus)
        layers[degree] = (
            degree_0 + extras[degree] * gain * (10 ** (landing / 20)).astype(np.float32)[:, None]
        ) * (10 ** (DEGREE_3_GAIN_DB / 20) if degree == 3 else 1.0)
    return dict(
        layers=layers,
        extras=extras,
        logs=logs,
        voice=voice * 10 ** (voice_db / 20),
        voice_db=voice_db,
        added_db=added_db,
        gaps=gaps,
        accents=accents,
    )


# ---- how close two renders are


def log_mel(y):
    """Log-mel spectrogram of a whole clip."""
    z = librosa.resample(y[: int(len(y) / SR * SR)].mean(1), orig_sr=SR, target_sr=22050)
    return np.log(librosa.feature.melspectrogram(y=z, sr=22050, n_mels=48) + 1e-8)


def mel_correlation(a, b):
    """Correlation of two log-mel spectrograms (0.94 or more: the same clip, see 11_selection)."""
    n = min(a.shape[1], b.shape[1])
    return round(float(np.corrcoef(a[:, :n].ravel(), b[:, :n].ravel())[0, 1]), 3)
