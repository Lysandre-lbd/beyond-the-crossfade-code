"""Stems only: an interlude made only of the real stems of A and B, glued bar by bar, nothing generated.

Four forms (keys F1 to F4, local to this folder); B always follows from its 0 s:
  F1 crossed section       A's drums go on, B's bass and "other" (its intro) over them.
  F2 break                 only A's drums (ending on A's fill before a chorus, if it has one).
  F3 question and answer   A's drums for 6 bars; A's and B's bass+other alternate (2, 2, 1, 1 bars).
  F4 false start           B's first 2 bars (no voice), then 2 bars of A's drums and bass.
Used through render_forms.py; the rules and the gates are in the README.
"""

import json
import subprocess
import tempfile
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

# ---- settings
SR = 44100
STEMS = ("drums", "bass", "other", "vocals")
BEFORE_S = 14.0  # seconds of A before the exit
AFTER_S = 16.0  # seconds of B after its first downbeat
ANTICLICK = int(0.003 * SR)  # 3 ms linear ramps at each edit
# a downbeat closer than 0.75 × the median bar to the previous one is dropped
SPURIOUS_DOWNBEAT = 0.75
EXIT_VOICE_TAIL_DB = -18.0  # voice tail in the 50 ms before the exit, under the voice's P95
# the voice pause around the exit lasts at least 0.3 s (it is not a gap between two syllables)
EXIT_VOICE_PAUSE_S = 0.3
EXIT_DRUM_BARS = 6  # A's drums must be present in the 6 bars after the exit ...
EXIT_DRUM_FLOOR_DB = -10.0  # ... each at most 10 dB under the song's median drum bar
EXIT_EARLIEST = 0.2  # exits between 20 % of the song ...
# ... and 8 bars + 2 s before its end (the longest form plays 8 bars of A after the exit)
EXIT_LAST_BARS = 8
# F2: a drum bar before a chorus is a fill if its onset strength is 15 % above the 3 bars before it
FILL_RATIO = 1.15
LEVEL_STEP_MAX_DB = 3.0  # rule 5: no level step above 3 dB at an edit (B's first downbeat excepted)
LEVEL_STEP_TARGET_DB = 2.5  # a step above this is brought back to 2.5 dB
GAIN_CAP_ENTERING_DB = 12.0  # first on what enters, up to ±12 dB
GAIN_CAP_CONTINUING_DB = 6.0  # then on what continues, up to ±6 dB
DROPOUT_BELOW_A_DB = -20.0  # drop-out gate: 100 ms windows 20 dB under A's level ...
DROPOUT_MAX_S = 0.15  # ... for 0.15 s or more
B_GAIN_CLIP_DB = 3.0  # B's gain = A's loudness − B's loudness, clipped to ±3 dB
PEAK_TARGET = 0.97  # the render is scaled down so that its peak is at most 0.97
HALF_TIME_BPM = 80  # below this, a song is felt in half-time
FORMS = {"F1": "crossed section", "F2": "break", "F3": "question and answer", "F4": "false start"}

# mean power in dB, and dB to linear gain
db = lambda x: float(10 * np.log10(np.mean(np.asarray(x, np.float64) ** 2) + 1e-12))
gain = lambda d: float(10 ** (d / 20))


# ---- 0. reading a song folder


def onset_envelope(y_mono, hop=128):
    S = np.abs(librosa.stft(y_mono, n_fft=1024, hop_length=hop))
    return np.r_[0, np.maximum(0, np.diff(np.log1p(20 * S), axis=1)).sum(0)]


def unit_beat_grid(beats, downbeats):
    """Same rule as 10_choosing/song.py."""
    b = np.array(beats, float)
    d = np.array(downbeats, float)
    flag = np.zeros(len(b), bool)
    flag[[int(np.argmin(np.abs(b - t))) for t in d]] = True
    if 60 / np.median(np.diff(b)) < HALF_TIME_BPM:
        mid = (b[:-1] + b[1:]) / 2
        nb = np.empty(2 * len(b) - 1)
        nb[0::2] = b
        nb[1::2] = mid
        nf = np.zeros(len(nb), bool)
        nf[0::2] = flag
        b, flag = nb, nf

    return b, flag


def refine_beats(b, drums_mono, search=0.028, win=6):
    """Same rule as 10_choosing/song.py."""
    hop = 128
    e = onset_envelope(drums_mono, hop)
    fr = SR / hop
    r = b.copy()
    pk = np.zeros(len(b))

    for i, t in enumerate(b):
        a, c = max(0, int((t - search) * fr)), min(len(e), int((t + search) * fr) + 1)
        if c > a:
            k = a + int(np.argmax(e[a:c]))
            pk[i] = e[k]
            r[i] = k / fr

    ok = pk > 0.3 * np.median(pk[pk > 0]) if (pk > 0).any() else np.zeros(len(b), bool)
    r = np.where(ok, r, b)
    n = len(r)
    ibi = np.diff(r)
    s = r.copy()

    for i in range(n):
        lo, hi = max(0, i - 12), min(n - 1, i + 12)
        p = np.median(ibi[lo:hi]) if hi > lo else ibi[0]
        j = np.arange(max(0, i - win), min(n, i + win + 1))
        s[i] = np.median(r[j] - (j - i) * p)

    return s


def voice_activity(v, hop_s=0.05):
    """Same rule as 10_choosing/song.py."""
    hop = int(hop_s * SR)
    n = len(v) // hop
    d = 20 * np.log10(np.sqrt((v[: n * hop].reshape(n, hop) ** 2).mean(1)) + 1e-9)
    thr = max(-42.0, np.percentile(d, 95) - 14.0)
    on = d > thr
    out = on.copy()

    # short gaps are closed
    run = 0
    for i, x in enumerate(on):
        if not x:
            run += 1
        else:
            if 0 < run <= 5:
                out[i - run : i] = True

            run = 0

    # short bursts are removed
    run = 0
    for i, x in enumerate(np.r_[out, False]):
        if x:
            run += 1
        else:
            if 0 < run <= 3:
                out[i - run : i] = False

            run = 0

    return out


def phrase_boundaries(beats, down_flags, segments):
    """Bar starts 4k bars after the start of the All-In-One section that holds them, rounded to 10 ms."""
    bar_starts = beats[:-1][down_flags[:-1]] if len(down_flags) == len(beats) else beats[down_flags]
    anchors = (
        sorted(
            {
                float(bar_starts[np.argmin(np.abs(bar_starts - s))])
                for s, e, lab in segments
                if lab not in ("start", "end")
            }
        )
        if segments
        else [float(bar_starts[0])]
    )
    out = []

    for d in bar_starts:
        start = max([b for b in anchors if b <= d + 1e-6], default=anchors[0])
        rank = int(np.sum((bar_starts >= start - 1e-6) & (bar_starts < d - 1e-6)))
        if rank % 4 == 0:
            out.append(round(float(d), 2))

    return out


# ---- 1. the songs


class Song:
    def __init__(self, song_dir):
        song_dir = Path(song_dir)
        self.id = song_dir.name

        # stems cut to a common length
        self.st = {
            k: sf.read(song_dir / "stems" / f"{k}.flac", dtype="float32", always_2d=True)[0]
            for k in STEMS
        }
        n = min(len(v) for v in self.st.values())
        self.st = {k: v[:n] for k, v in self.st.items()}
        self.n = n

        # beat grid, refined on the drums
        z = np.load(song_dir / "beats.npz")
        b, flag = unit_beat_grid(z["bt_beats"], z["bt_downbeats"])
        b = refine_beats(b, self.st["drums"].mean(1))

        sec = song_dir / "sections.json"
        if not sec.exists():
            raise SystemExit(
                f"{self.id}: sections.json is needed (phrase boundaries, F2's chorus); "
                "run 00_data with All-In-One"
            )

        self.sections = [
            (float(g["start"]), float(g["end"]), g["label"])
            for g in json.load(open(sec))["segments"]
        ]
        self.phrase_boundaries = phrase_boundaries(b, flag, self.sections)

        # spurious downbeats dropped (SPURIOUS_DOWNBEAT)
        d = b[flag]
        md = float(np.median(np.diff(d)))
        kept = [d[0]]

        for t in d[1:]:
            if t - kept[-1] >= SPURIOUS_DOWNBEAT * md:
                kept.append(t)

        self.down = np.array(kept)
        self.beats = b

        # voice activity and voice level on a 50 ms grid
        self.voc = voice_activity(self.st["vocals"].mean(1))
        self.duration = n / SR
        v = self.st["vocals"].mean(1)
        h = int(0.05 * SR)
        m = len(v) // h
        self.voc_db = 10 * np.log10((v[: m * h].reshape(m, h) ** 2).mean(1) + 1e-12)
        self.voc_ref = float(np.percentile(self.voc_db, 95))

    def i_bar(self, t):
        return int(np.argmin(np.abs(self.down - t)))

    def bar_length(self, t, before=True):
        """Median of the 4 bars before t (before=True) or after it."""
        i = self.i_bar(t)
        a, b = (max(0, i - 4), i) if before else (i, min(len(self.down) - 1, i + 4))
        return float(np.median(np.diff(self.down[a : b + 1])))

    def bar_beats(self, i, n=1):
        """The 4n + 1 beat times of the n bars from downbeat i: the real beats when a bar has 4, else an even split."""
        out = []
        for j in range(i, i + n):
            a, b = self.down[j], self.down[j + 1]
            bt = self.beats[(self.beats >= a - 0.03) & (self.beats < b - 0.03)]
            out += (
                list(bt)
                if len(bt) == 4 and abs(bt[0] - a) < 0.03
                else list(np.linspace(a, b, 5)[:4])
            )

        return np.array(out + [self.down[i + n]])

    def voice_on(self, t0, t1):
        return bool(self.voc[max(0, int(t0 / 0.05)) : max(0, int(t1 / 0.05)) + 1].any())

    def voice_tail_db(self, t0, t1):
        """Loudest 10 ms of the voice on [t0, t1), in dB under its loud level (P95 of 50 ms frames)."""
        v = self.st["vocals"][int(t0 * SR) : int(t1 * SR)].mean(1)
        h = int(0.01 * SR)
        m = max(1, len(v) // h)
        return float(
            10 * np.log10((v[: m * h].reshape(m, h) ** 2).mean(1) + 1e-12).max() - self.voc_ref
        )

    def first_voice(self):
        return int(np.argmax(self.voc)) * 0.05

    def mix(self, t0, t1, stems=STEMS):
        a, b = int(round(t0 * SR)), int(round(t1 * SR))
        x = np.zeros((b - a, 2), np.float32)
        a0 = max(0, a)
        b0 = min(self.n, b)

        for p in stems:
            x[a0 - a : b0 - a] += self.st[p][a0:b0]

        return x

    def loudness(self):
        x = sum(self.st.values()).mean(1)
        return float(
            np.median([db(x[i : i + SR]) for i in range(20 * SR, len(x) - 20 * SR, 2 * SR)])
        )


# ---- 2. the exits of A


def on_phrase_boundary(A, t):
    """Rule 1: t is a downbeat on a phrase boundary (of the song card, or 4k bars from an end of its section)."""
    if abs(A.down[A.i_bar(t)] - t) > 0.05:
        return False, "not a downbeat"

    if min(abs(f - t) for f in A.phrase_boundaries) < 0.15:
        return True, "phrase boundary of the song card"

    i = A.i_bar(t)
    for s0, e0, lab in A.sections:
        if s0 - 0.5 <= t < e0 + 0.5:
            for b, name in ((s0, "from the start"), (e0, "before the end")):
                n = abs(i - A.i_bar(b))
                if n % 4 == 0 and n > 0 and abs(A.down[A.i_bar(b)] - b) < 0.6:
                    return True, f"{n} bars {name} of section '{lab}' ({b:.1f} s)"

    return False, "neither a card boundary nor 4k bars from a section"


def check_exit(A, t, n_drum_bars=EXIT_DRUM_BARS):
    """Is t a valid exit: a phrase boundary, the sung phrase over (silent 0.10 s before t, tail and pause within the
    EXIT_VOICE_* settings), A's drums present in the bars after it (the forms play them)? Returns (ok, details).
    """
    ok_f, why_f = on_phrase_boundary(A, t)
    k = int(t / 0.05)
    v = A.voc

    # the voice pause around t: from frame a to frame b
    a = k
    while a > 0 and not v[a - 1]:
        a -= 1

    b = k
    while b < len(v) and not v[b]:
        b += 1

    # A's drums in the bars after t, against the song's median drum bar
    i = A.i_bar(t)
    dr = A.st["drums"].mean(1)
    if not hasattr(A, "median_drum_db"):
        A.median_drum_db = float(
            np.median(
                [
                    db(dr[int(A.down[j] * SR) : int(A.down[j + 1] * SR)])
                    for j in range(len(A.down) - 1)
                ]
            )
        )

    drums = [
        round(db(dr[int(A.down[j] * SR) : int(A.down[j + 1] * SR)]) - A.median_drum_db, 1)
        for j in range(i, min(i + n_drum_bars, len(A.down) - 1))
    ]

    d = dict(
        t=round(float(t), 2),
        boundary=ok_f,
        boundary_why=why_f,
        voice_silent=not A.voice_on(t - 0.10, t - 0.001),
        tail_db=round(A.voice_tail_db(t - 0.05, t), 1),
        last_phrase_end_s=round(a * 0.05, 2),
        voice_back_s=round(b * 0.05, 2) if b < len(v) else None,
        pause_s=round((b - a) * 0.05, 2),
        drums_A_after_db=drums,
    )
    d["voice_ok"] = bool(
        d["voice_silent"]
        and d["tail_db"] <= EXIT_VOICE_TAIL_DB
        and d["pause_s"] >= EXIT_VOICE_PAUSE_S
    )
    d["drums_ok"] = bool(len(drums) == n_drum_bars and min(drums) >= EXIT_DRUM_FLOOR_DB)
    return bool(ok_f and d["voice_ok"] and d["drums_ok"]), d


def find_exits(A):
    """Every valid exit between 20 % of the song and 8 bars + 2 s before its end."""
    last = A.duration - EXIT_LAST_BARS * float(np.median(np.diff(A.down))) - 2.0
    out = []

    for t in A.down:
        if EXIT_EARLIEST * A.duration <= t <= last:
            ok, d = check_exit(A, float(t))
            if ok:
                out.append(d)

    return out


# ---- 3. the forms
# A plan: N interlude bars (A's bars); kB bars of B per interlude bar (1, or 2 when B's tempo is
# double); pieces of stems dict(stem="drums_A"|"rest_A"|"bass_A"|"drums_B"|"rest_B", i0, i1,
# src=[source downbeat index of each interlude bar]).
# "rest" = bass + other. Never a voice in the interlude.
PIECES = {
    "drums_A": ("A", ("drums",)),
    "rest_A": ("A", ("bass", "other")),
    "bass_A": ("A", ("bass",)),
    "drums_B": ("B", ("drums",)),
    "rest_B": ("B", ("bass", "other")),
}
LAYER = {
    "drums_A": "drums",
    "drums_B": "drums",
    "rest_A": "rest",
    "bass_A": "rest",
    "rest_B": "rest",
}


def bars_ratio(A, B, tA):
    """kB: B bars per interlude bar, the ratio among 0.5, 1, 2 closest to A's bar / B's bar."""
    mA = A.bar_length(tA)
    mB = float(np.median(np.diff(B.down[:5])))
    k = min((0.5, 1.0, 2.0), key=lambda k: abs(np.log(mA / (k * mB))))
    return int(k) if k >= 1 else k, mA, mB


def intro_bars_of_B(B):
    """Whole bars of B before its first voice (+0.1 s: the voice grid step and a spoken pick-up)."""
    v = B.first_voice()
    return int(np.sum(B.down[1:] <= v + 0.1)), v


def fill_of_A(A, tA, n):
    """F2: the drum bar just before a chorus of A whose onset strength is FILL_RATIO above the 3 bars before it;
    the one closest to the exit. Returns (first source bar or None, details)."""
    d = A.st["drums"].mean(1)
    cands = []

    for (s0, e0, lab), (p0, pe, plab) in zip(A.sections[1:], A.sections[:-1]):
        if lab != "chorus" or plab == "chorus":
            continue

        i = A.i_bar(s0)
        if abs(A.down[i] - s0) > 0.6 or i < 4 or i - n < 0:
            continue

        f = [
            float(
                librosa.onset.onset_strength(
                    y=d[int(A.down[j] * SR) : int(A.down[j + 1] * SR)].astype(np.float32), sr=SR
                ).mean()
            )
            for j in range(i - 4, i)
        ]
        r = f[-1] / (np.mean(f[:3]) + 1e-9)
        cands.append(
            dict(
                chorus_s=round(float(A.down[i]), 2),
                fill_bar_s=round(float(A.down[i - 1]), 2),
                ratio=round(float(r), 2),
                i=i,
            )
        )

    fills = [c for c in cands if c["ratio"] >= FILL_RATIO]
    if not fills:
        return None, dict(fill=None, candidates=cands)

    c = min(fills, key=lambda c: abs(c["chorus_s"] - tA))
    return c["i"] - n, dict(fill=c, candidates=cands)


def make_plan(form, A, B, tA):
    """The plan of a form at exit tA: (plan, notes); plan is None when the form cannot be built (notes say why)."""
    kB, mA, mB = bars_ratio(A, B, tA)
    iA = A.i_bar(tA)
    notes = dict(
        kB=kB, bar_A_s=round(mA, 3), bar_B_s=round(mB, 3), exit_A_s=round(float(A.down[iA]), 2)
    )
    nB, v = intro_bars_of_B(B)
    notes.update(intro_B_bars=nB, first_voice_B_s=round(v, 2))

    P = []
    if form == "F1":
        if nB >= 8 * kB:
            n = 8
            srcB = [j * kB for j in range(n)]
            notes["F1"] = f"8 bars (B's intro: {nB} bars before its voice)"
        elif nB >= 4 * kB:
            n = 4
            srcB = [j * kB for j in range(n)]
            notes["F1"] = f"fallback: 4 bars (B's intro: {nB} bars before its voice, fewer than 8)"
        elif kB == 2 and nB >= 4:
            n = 4
            srcB = [0, 2, 0, 2]
            notes["F1"] = (
                f"fallback: B's intro ({nB} bars) does not give 4 interlude bars (8 of B); "
                "its first 4 bars are played twice"
            )
        else:
            n = 4
            srcB = [j * kB for j in range(n)]
            notes["F1"] = (
                f"DEVIATION: B's intro has only {nB} bar(s) before its first voice ({v:.2f} s); "
                "built anyway with B's first 4 bars, vocal stem removed"
            )
            notes["deviation"] = notes["F1"]

        P = [
            dict(stem="drums_A", i0=0, i1=n, src=[iA + j for j in range(n)]),
            dict(stem="rest_B", i0=0, i1=n, src=srcB),
        ]
    elif form == "F2":
        n = 4 if mA <= 2.5 else 2
        i0s, det = fill_of_A(A, tA, n)
        notes["F2_fill"] = det
        if i0s is None:
            i0s = iA
            notes["F2"] = (
                f"{n} bars of A's drums, those after the exit (no fill found before a chorus of A)"
            )
        else:
            notes["F2"] = (
                f"{n} bars of A's drums, ending on its fill before the chorus "
                f"at {det['fill']['chorus_s']} s"
            )

        P = [dict(stem="drums_A", i0=0, i1=n, src=[i0s + j for j in range(n)])]
    elif form == "F3":
        n = 6
        notes["F3"] = (
            "A's drums for 6 bars; rest of A (bars 1-2 after the exit), rest of B (its bars 1-2), "
            "rest of A (bar 5), rest of B (its bar 3), then B at 0 s"
        )
        P = [
            dict(stem="drums_A", i0=0, i1=6, src=[iA + j for j in range(6)]),
            dict(stem="rest_A", i0=0, i1=2, src=[iA, iA + 1]),
            dict(stem="rest_B", i0=2, i1=4, src=[0, kB]),
            dict(stem="rest_A", i0=4, i1=5, src=[iA + 4]),
            dict(stem="rest_B", i0=5, i1=6, src=[2 * kB]),
        ]
    elif form == "F4":
        nb = 2 // kB if kB >= 1 else 4
        n = nb + 2
        notes["F4"] = (
            "B's first 2 bars without voice; then 2 bars of A (drums and bass), "
            "A picking up where it stopped; then B at 0 s"
        )
        P = [
            dict(stem="drums_B", i0=0, i1=nb, src=[j * kB for j in range(nb)]),
            dict(stem="rest_B", i0=0, i1=nb, src=[j * kB for j in range(nb)]),
            dict(stem="drums_A", i0=nb, i1=n, src=[iA, iA + 1]),
            dict(stem="bass_A", i0=nb, i1=n, src=[iA, iA + 1]),
        ]

    # source bars per interlude bar, and source times, of each piece
    for p in P:
        p["kS"] = 1 if PIECES[p["stem"]][0] == "A" else kB
        S = A if PIECES[p["stem"]][0] == "A" else B
        p["src_s"] = [round(float(S.down[j]), 2) if j < len(S.down) else None for j in p["src"]]

    # every source bar must exist in its song
    for p in P:
        S = A if PIECES[p["stem"]][0] == "A" else B
        if max(p["src"]) + p["kS"] >= len(S.down):
            return None, dict(notes, failure=f"{p['stem']}: not enough bars in the song")

    return dict(form=form, N=n, kB=kB, mA=mA, mB=mB, iA=iA, tA=float(A.down[iA]), pieces=P), notes


# ---- 4. the render


def interlude_grid(pl):
    """4N + 1 beat times (s from the exit); the beat length glides geometrically from A's to B's (rule 3)."""
    NB = 4 * pl["N"]
    rho = pl["kB"] * pl["mB"] / pl["mA"]
    tau = pl["mA"] / 4 * rho ** (np.arange(NB) / max(1, NB - 1))
    return np.concatenate([[0.0], np.cumsum(tau)])


def warp(x, src_t, dst_t, pitch=0.0):
    """Time-map x (audio of src_t[0]..src_t[-1]) onto dst_t with Rubber Band R3, pitch kept."""
    src_t = np.asarray(src_t, float)
    dst_t = np.asarray(dst_t, float)
    L = float(dst_t[-1] - dst_t[0])
    n = int(round(L * SR))
    ratio = np.diff(dst_t) / np.maximum(np.diff(src_t), 1e-9)
    if (
        abs(pitch) < 1e-3
        and np.all(np.abs(ratio - 1) < 0.0015)
        and abs(L - (src_t[-1] - src_t[0])) < 0.004
    ):
        # identity: untouched audio
        return np.pad(x, ((0, max(0, n - len(x))), (0, 0)))[:n].astype(np.float32)

    # time map for Rubber Band: source sample, target sample
    with tempfile.TemporaryDirectory() as td:
        sf.write(f"{td}/i.wav", x, SR, subtype="FLOAT")
        with open(f"{td}/m.txt", "w") as f:
            last = (-1, -1)
            for p, q in zip(src_t, dst_t):
                a, c = int(round((p - src_t[0]) * SR)), int(round((q - dst_t[0]) * SR))

                # the origin (0 0) is implicit: writing it makes Rubber Band compute
                # a 0/0 ratio and drop the first interval's stretch
                if a > 0 and c > 0 and a > last[0] and c > last[1]:
                    f.write(f"{a} {c}\n")
                    last = (a, c)

        cmd = (
            ["rubberband", "-q", "-3", "-D", f"{L:.6f}", "-M", f"{td}/m.txt"]
            + (["-p", f"{pitch:.4f}"] if abs(pitch) > 1e-3 else [])
            + [f"{td}/i.wav", f"{td}/o.wav"]
        )
        r = subprocess.run(cmd, check=True, capture_output=True, text=True)
        if "WARNING" in (r.stderr or "") or "NaN" in (r.stderr or ""):
            raise RuntimeError("rubberband: " + r.stderr.strip()[:300])

        y = sf.read(f"{td}/o.wav", dtype="float32", always_2d=True)[0]

    return np.pad(y, ((0, max(0, n - len(y))), (0, 0)))[:n]


def fit_bars(S, stems, src_bars, kS, T, i0):
    """Contiguous source bars (kS per interlude bar) warped onto interlude bars i0, i0+1, ... of grid T, each source
    beat on its grid beat (half-beat when kS = 2). Returns the audio of [T[4 i0], T[4 (i0+n)])."""
    n = len(src_bars)
    src = S.bar_beats(src_bars[0], n * kS)
    dst = []

    for j in range(n):
        tg = T[4 * (i0 + j) : 4 * (i0 + j) + 5]
        if kS == 1:
            dst += list(tg[:4])
        else:
            dst += [x for a, b in zip(tg[:4], tg[1:5]) for x in (a, (a + b) / 2)]

    dst.append(T[4 * (i0 + n)])
    dst = np.array(dst)
    src = np.asarray(src)
    if len(src) != len(dst):
        raise RuntimeError(f"anchors {len(src)} against {len(dst)}")

    # 0.25 s margins, cut afterwards: they carry the stretch ratio of the first and last beat
    mg = 0.25
    r0 = (dst[1] - dst[0]) / (src[1] - src[0])
    r1 = (dst[-1] - dst[-2]) / (src[-1] - src[-2])
    s0 = max(0.0, src[0] - mg)
    m0 = src[0] - s0
    src_a = np.concatenate([[s0], src, [src[-1] + mg]])
    dst_a = np.concatenate([[dst[0] - m0 * r0], dst, [dst[-1] + mg * r1]])
    x = S.mix(s0, src[-1] + mg, stems)
    y = warp(x, src_a, dst_a)
    a = int(round(m0 * r0 * SR))
    L = int(round(dst[-1] * SR)) - int(round(dst[0] * SR))
    return y[a : a + L]


def anticlick(x, start=True, end=True):
    x = x.copy()
    r = np.linspace(0, 1, ANTICLICK, dtype=np.float32)[:, None]
    if start and len(x) > 2 * ANTICLICK:
        x[:ANTICLICK] *= r

    if end and len(x) > 2 * ANTICLICK:
        x[-ANTICLICK:] *= r[::-1]

    return x


def render(A, B, pl, gB):
    """dict(tracks={name: full-length audio}, tonal={name: tonal stems only}, T (grid, s from the exit),
    n0 (exit sample), nF (B's first downbeat sample), activity={name: [(t0, t1, source)]})."""
    T = interlude_grid(pl)
    n0 = int(BEFORE_S * SR)
    LI = float(T[-1])
    nF = n0 + int(round(LI * SR))
    d0 = float(B.down[0])
    L = nF + int(AFTER_S * SR)
    trk, ton, act = {}, {}, {}

    # A before the exit, its voice included (the phrase is finished)
    pre = A.mix(pl["tA"] - BEFORE_S, pl["tA"])
    trk["A_before"] = np.zeros((L, 2), np.float32)
    trk["A_before"][:n0] = anticlick(pre, start=False)
    ton["A_before"] = np.zeros((L, 2), np.float32)
    ton["A_before"][:n0] = A.mix(pl["tA"] - BEFORE_S, pl["tA"], ("bass", "other"))
    act["A_before"] = [(-BEFORE_S, 0.0, "A")]

    # a piece whose source bars jump (a repeat) is fitted run by run
    for m in pl["pieces"]:
        name = m["stem"]
        side, stems = PIECES[name]
        S = A if side == "A" else B
        g = 1.0 if side == "A" else gB
        trk.setdefault(name, np.zeros((L, 2), np.float32))
        ton.setdefault(name, np.zeros((L, 2), np.float32))
        act.setdefault(name, [])

        runs, cur = [], [0]
        for j in range(1, len(m["src"])):
            if m["src"][j] == m["src"][j - 1] + m["kS"]:
                cur.append(j)
            else:
                runs.append(cur)
                cur = [j]

        runs.append(cur)
        for r in runs:
            i0 = m["i0"] + r[0]
            y = fit_bars(S, stems, [m["src"][j] for j in r], m["kS"], T, i0) * g
            a = n0 + int(round(T[4 * i0] * SR))
            trk[name][a : a + len(y)] += anticlick(y)
            if name != "drums_A" and name != "drums_B":
                ton[name][a : a + len(y)] += anticlick(y)

            act[name].append(
                (
                    float(T[4 * i0]),
                    float(T[4 * (i0 + len(r))]),
                    f"{side}: source bars at {[m['src_s'][j] for j in r]} s "
                    f"({m['kS']} source bar(s) per interlude bar)",
                )
            )

    # B from 0 s, its first downbeat on the last edit (its pick-up overlaps the interlude's end)
    yb = B.mix(0.0, d0 + AFTER_S) * gB
    a = nF - int(round(d0 * SR))
    trk["B"] = np.zeros((L, 2), np.float32)
    trk["B"][a : a + len(yb)] = yb[: L - a]
    ton["B"] = np.zeros((L, 2), np.float32)
    ton["B"][a : a + len(yb)] = (B.mix(0.0, d0 + AFTER_S, ("bass", "other")) * gB)[: L - a]
    act["B"] = [(LI - d0, LI + AFTER_S, "B at 0 s")]
    return dict(tracks=trk, tonal=ton, T=T, n0=n0, nF=nF, LI=LI, L=L, activity=act, d0B=d0)


# ---- 5. the levels


def edits(pl):
    """Edits (interlude bar indices): 0 (A's exit), N (B's first downbeat), every piece start/end and source jump."""
    bounds = sorted(
        {0, pl["N"]} | {m["i0"] for m in pl["pieces"]} | {m["i1"] for m in pl["pieces"]}
    )

    for m in pl["pieces"]:
        for j in range(1, len(m["src"])):
            if m["src"][j] != m["src"][j - 1] + m["kS"]:
                bounds.append(m["i0"] + j)

    return sorted(set(bounds))


def layers_at(pl, i, side):
    """What plays just before (side=-1) or after (side=+1) interlude bar i: {drums: (piece, source), rest: ...}."""
    out = {"drums": None, "rest": None}
    if side < 0 and i == 0:
        return {"drums": ("A", "A"), "rest": ("A", "A"), "voice": "A (phrase finished)"}

    if side > 0 and i == pl["N"]:
        return {"drums": ("B", "B at 0 s"), "rest": ("B", "B at 0 s")}

    k = i if side > 0 else i - 1
    for m in pl["pieces"]:
        if m["i0"] <= k < m["i1"]:
            out[LAYER[m["stem"]]] = (
                m["stem"],
                f"bar of {PIECES[m['stem']][0]} at {m['src_s'][k - m['i0']]} s",
            )

    return out


def level_windows(rd, pl, i):
    """Level windows of edit i: one whole bar on each side (same metric content; a 1 s window favours the downbeat)."""
    T = rd["T"]
    N = pl["N"]
    before = pl["mA"] if i == 0 else T[4 * i] - T[4 * i - 4]
    after = pl["kB"] * pl["mB"] if i == N else T[4 * i + 4] - T[4 * i]
    return int(round(before * SR)), int(round(after * SR))


def level_gains(rd, pl):
    """Constant gains per piece, set edit by edit (rule 5); B's first downbeat is exempt."""
    T = rd["T"]
    n0 = rd["n0"]
    env = {k: np.ones(rd["L"], np.float32) for k in rd["tracks"]}
    log = []

    def mixed():
        return sum(rd["tracks"][k] * env[k][:, None] for k in rd["tracks"])

    for i in edits(pl):
        if i == pl["N"]:
            continue

        c = n0 + int(round(T[4 * i] * SR))

        # what enters at this edit, what continues through it
        entering = [
            m["stem"]
            for m in pl["pieces"]
            if m["i0"] == i
            or (
                i > m["i0"]
                and i < m["i1"]
                and m["src"][i - m["i0"]] != m["src"][i - m["i0"] - 1] + m["kS"]
            )
        ]
        if i == 0:
            entering = [m["stem"] for m in pl["pieces"] if m["i0"] == 0]

        continuing = [
            m["stem"] for m in pl["pieces"] if m["i0"] < i < m["i1"] and m["stem"] not in entering
        ]
        target = sorted(set(entering)) or sorted(set(continuing))

        wa, wb = level_windows(rd, pl, i)
        y = mixed()
        before = db(y[c - wa : c].mean(1))
        s0 = db(y[c : c + wb].mean(1)) - before
        if abs(s0) <= LEVEL_STEP_TARGET_DB or not target:
            log.append(dict(edit_bar=i, raw_step_db=round(s0, 2), gain_db=0.0, on=target))
            continue

        def search(target, cap):
            best = None
            fixed = sum(
                rd["tracks"][k][c : c + wb] * env[k][c : c + wb, None]
                for k in rd["tracks"]
                if k not in target
            )
            var = sum(rd["tracks"][k][c : c + wb] * env[k][c : c + wb, None] for k in target)

            for g in sorted(
                np.round(np.arange(-cap, cap + 0.01, 0.1), 1), key=lambda g: (abs(g), g)
            ):
                s = db((fixed + gain(g) * var).mean(1)) - before
                if abs(s) <= LEVEL_STEP_TARGET_DB:
                    return g, s

                if best is None or abs(s) < abs(best[1]):
                    best = (g, s)

            return best

        def apply(target, g):
            for k in target:
                v0 = env[k][c - 1]
                env[k][c:] *= gain(g)

                # the gain changes on the 3 ms anti-click, never a ramp
                env[k][c : c + ANTICLICK] = np.linspace(v0, env[k][c + ANTICLICK], ANTICLICK)

        steps = []

        # 1) gain on what enters (±12 dB: balance B's instruments against A's)
        if entering:
            g, s = search(sorted(set(entering)), GAIN_CAP_ENTERING_DB)
            apply(sorted(set(entering)), g)
            steps.append(
                dict(
                    on=sorted(set(entering)),
                    gain_db=round(float(g), 1),
                    step_after_db=round(float(s), 2),
                )
            )

        # 2) otherwise, or if not enough: gain on what continues (±6 dB)
        if (not entering or abs(s) > LEVEL_STEP_TARGET_DB) and continuing:
            g, s = search(sorted(set(continuing)), GAIN_CAP_CONTINUING_DB)
            apply(sorted(set(continuing)), g)
            steps.append(
                dict(
                    on=sorted(set(continuing)),
                    gain_db=round(float(g), 1),
                    step_after_db=round(float(s), 2),
                )
            )

        log.append(
            dict(
                edit_bar=i,
                raw_step_db=round(s0, 2),
                steps=steps,
                step_after_gain_db=round(float(s), 2) if steps else round(s0, 2),
            )
        )

    return env, log


# ---- 6. the rules and the gates

PROFILE_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
PROFILE_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
NOTE_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]


def key_of(x):
    """Krumhansl–Schmuckler on the mean CQT chroma: (name, key-signature fifth 0-11, chroma), or None if too quiet."""
    m = x.mean(1)
    if len(m) < SR // 2 or db(m) < -50:
        return None

    c = librosa.feature.chroma_cqt(
        y=librosa.resample(m, orig_sr=SR, target_sr=22050), sr=22050, hop_length=1024
    ).mean(1)
    best = None

    for p in range(12):
        for prof, mode in ((PROFILE_MAJOR, "major"), (PROFILE_MINOR, "minor")):
            r = float(np.corrcoef(np.roll(prof, p), c)[0, 1])
            if best is None or r > best[0]:
                best = (r, p, mode)

    r, p, mode = best
    maj = p if mode == "major" else (p + 3) % 12
    return f"{NOTE_NAMES[p]} {mode}", (maj * 7) % 12, c


def fifths_apart(a, b):
    d = abs(a - b) % 12
    return min(d, 12 - d)


def rules_and_gates(rd, pl, env, A, B, exit_info):
    """rd: the render (render); pl: the plan; env: the gain of each track (level_gains); A, B: the songs; exit_info: the
    details of check_exit. Returns (report: the rules at each edit, the gates that refuse, the drop-out; the mix)."""
    T = rd["T"]
    n0, nF = rd["n0"], rd["nF"]
    y = sum(rd["tracks"][k] * env[k][:, None] for k in rd["tracks"])
    ton = sum(rd["tonal"][k] * env[k][:, None] for k in rd["tonal"])
    mm = y.mean(1)
    gates = []
    cuts = []
    prev = None

    for i in edits(pl):
        c = n0 + int(round(T[4 * i] * SR)) if i < pl["N"] else nF
        tz = (c - n0) / SR

        # rule 2: which layers change at this edit
        av, ap = layers_at(pl, i, -1), layers_at(pl, i, +1)
        changed = []

        for lay in ("drums", "rest"):
            x0, x1 = av.get(lay), ap.get(lay)
            id0 = x0[0][-1] if x0 else None
            id1 = x1[0][-1] if x1 else None
            if (x0 is None) != (x1 is None) or (x0 and x1 and id0 != id1):
                changed.append(lay)

        # level step and key on each side
        wa, wb = level_windows(rd, pl, i)
        step = db(mm[c : c + wb]) - db(mm[c - wa : c])
        bar = int(round(pl["mA"] * SR))
        step_1s = db(mm[c : c + SR]) - db(mm[c - SR : c])
        ka, kb = key_of(ton[c - bar : c]), key_of(ton[c : c + bar])
        tonal = dict(
            before=ka[0] if ka else "no tonal instrument",
            after=kb[0] if kb else "no tonal instrument",
            fifths_apart=fifths_apart(ka[1], kb[1]) if ka and kb else None,
            chroma_correlation=(
                round(float(np.corrcoef(ka[2], kb[2])[0, 1]), 2) if ka and kb else None
            ),
        )

        # rule 3: beat length just before and just after the edit
        if i == 0:
            beat_before = float(
                np.median(np.diff(A.beats[(A.beats > pl["tA"] - 2.5) & (A.beats < pl["tA"])]))
            )
        else:
            beat_before = float(T[4 * i] - T[4 * i - 1])

        if i == pl["N"]:
            beat_after = pl["kB"] * float(
                np.median(
                    np.diff(B.beats[(B.beats >= B.down[0] - 0.03) & (B.beats <= B.down[4] + 0.03)])
                )
            )
        else:
            beat_after = float(T[4 * i + 1] - T[4 * i])

        # rule 1: bars since the previous edit
        nm = i - prev if prev is not None else None
        r1 = dict(
            downbeat=True,
            bars_since_previous_edit=nm,
            in_bars_of_B=nm * pl["kB"] if nm is not None else None,
            ok=(
                exit_info["boundary"] if i == 0 else bool(nm in (4, 8) or (nm * pl["kB"]) in (4, 8))
            ),
        )
        if i == 0:
            r1["exit_boundary"] = exit_info["boundary_why"]

        cuts.append(
            dict(
                interlude_bar=i,
                t_render_s=round(c / SR, 2),
                t_from_exit_s=round(tz, 2),
                name=(
                    "A's exit"
                    if i == 0
                    else (
                        "B's first downbeat (B at 0 s)"
                        if i == pl["N"]
                        else f"edit after {i} bar(s)"
                    )
                ),
                before=dict(av),
                after=dict(ap),
                what_changes=changed
                or (
                    ["nothing (A goes on without its voice, which finished its phrase)"]
                    if i == 0
                    else ["nothing: same stems, the source restarts earlier (repeat)"]
                ),
                level_step_db=round(step, 2),
                level_step_windows="one whole bar on each side",
                level_step_1s_db=round(step_1s, 2),
                key=tonal,
                rule1=r1,
                rule2_one_thing_at_a_time=len(changed) <= 1,
                rule3=dict(
                    beat_before_s=round(beat_before, 4),
                    beat_after_s=round(beat_after, 4),
                    diff_pct=round(100 * (beat_after / beat_before - 1), 2),
                    ok=abs(beat_after / beat_before - 1) <= 0.02,
                ),
                rule4="no ramp: clean edit, 3 ms anti-click",
                rule5=dict(
                    exempt=i == pl["N"], ok=(i == pl["N"]) or abs(step) <= LEVEL_STEP_MAX_DB
                ),
            )
        )
        prev = i
        if i != pl["N"] and abs(step) > LEVEL_STEP_MAX_DB:
            gates.append(
                f"rule 5: level step of {step:+.1f} dB at the edit at {tz:.2f} s (more than 3 dB)"
            )

    # drop-out, searched from 0.5 s before the exit to 0.25 s after B's first downbeat
    ref = float(np.median([db(mm[i : i + SR // 2]) for i in range(2 * SR, 13 * SR, SR // 4)]))
    wn = int(0.1 * SR)
    hp = wn // 4
    run = best = 0
    where = None

    for i_ in range(int((BEFORE_S - 0.5) * SR), min(len(mm) - wn, nF + int(0.25 * SR)), hp):
        run = run + 1 if db(mm[i_ : i_ + wn]) - ref < DROPOUT_BELOW_A_DB else 0
        if run > best:
            best = run
            where = (i_ + wn) / SR - BEFORE_S

    dropout = round(best * hp / SR, 2)
    if dropout >= DROPOUT_MAX_S:
        gates.append(
            f"drop-out of {dropout:.2f} s (−20 dB under A), ending {where:.2f} s after the exit"
        )

    # voice gates
    if not exit_info["voice_ok"]:
        gates.append(f"voice cut at A's exit ({exit_info})")

    if [m["stem"] for m in pl["pieces"] if "vocals" in PIECES[m["stem"]][1]]:
        gates.append("voice in the interlude")

    # two drum kits at once
    dr = sorted([(a, b) for k in ("drums_A", "drums_B") for a, b, _ in rd["activity"].get(k, [])])
    two = any(b0 > a1 + 1e-6 for (a0, b0), (a1, b1) in zip(dr, dr[1:]))
    d0 = rd["d0B"]
    bd = B.st["drums"][: int(d0 * SR)].mean(1)
    bref = float(
        np.median([db(B.st["drums"][i : i + SR].mean(1)) for i in range(10 * SR, 60 * SR, SR)])
    )
    pre_B_drums = round(db(bd) - bref, 1) if len(bd) > 100 else None
    drums_at_end = any(b >= rd["LI"] - 1e-6 and a < rd["LI"] for a, b in dr)
    if two:
        gates.append("two drum kits at once in the interlude")

    if pre_B_drums is not None and pre_B_drums > -30 and drums_at_end:
        gates.append(
            f"two drum kits at once: B's drums before its first downbeat "
            f"({pre_B_drums} dB under its median) over the interlude's"
        )

    return (
        dict(
            edits=cuts,
            gates=gates,
            passes=not gates,
            dropout_s=dropout,
            drums_B_before_first_downbeat_db=pre_B_drums,
            voice_B_before_first_downbeat=B.voice_on(0, d0),
        ),
        y,
    )


# ---- 7. the four forms at one exit


def B_gain(A, B):
    """B is brought to A's loudness, within ±3 dB."""
    return gain(float(np.clip(A.loudness() - B.loudness(), -B_GAIN_CLIP_DB, B_GAIN_CLIP_DB)))


def render_form(A, B, form, exit_info, gB):
    """One form at one exit: (report, peak-scaled audio), or (report, None) when the form cannot be built."""
    pl, notes = make_plan(form, A, B, exit_info["t"])
    r = dict(form=form, form_name=FORMS[form], exit_A_s=exit_info["t"], notes=notes)
    if pl is None:
        r.update(feasible=False, passes=False, gates=[notes.get("failure")])
        return r, None

    rd = render(A, B, pl, gB)
    env, log = level_gains(rd, pl)
    rg, y = rules_and_gates(rd, pl, env, A, B, exit_info)
    pk = float(np.abs(y).max())
    sc = min(1.0, PEAK_TARGET / pk)
    r.update(
        feasible=True,
        duration_s=round(len(y) / SR, 2),
        zone_start_s=BEFORE_S,
        zone_end_s=round(rd["nF"] / SR, 2),
        interlude_s=round(rd["LI"], 2),
        interlude_bars=pl["N"],
        kB=pl["kB"],
        plan=[dict(m) for m in pl["pieces"]],
        activity=rd["activity"],
        gains=log,
        peak_scale=round(sc, 3),
        **rg,
    )
    return r, (y * sc).astype(np.float32)
