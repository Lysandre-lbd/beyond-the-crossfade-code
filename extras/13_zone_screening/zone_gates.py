"""The automatic gates of the full system taken as a measure, recomputed on the sound of a finished clip.

Same windows and thresholds as the full system, which measures them on the render with the skeleton next to it:
  1. gate_entry_jump_db   first second of the zone against the second before; refused if |jump| > 1 dB;
  2. gate_dip_s           drop-out: longest stretch 20 dB under the median level of A (0.1 s windows every 25 ms), from 0.5 s
                          before the zone to 0.25 s after its end; refused if >= 0.15 s;
  3. gate_exit_jump_db    2 s after the zone against the 2 s before its end. Value only: its threshold needs the real B;
  4. gate_voice_s         Demucs "vocals" stem against the mix, 1 s windows every 0.5 s; refused if the voice is at -15 dB or
                          more for 1 s or more. On a page clip a real voice laid back in the zone counts as an invented voice.
  gates_failures = number of refusals among 1, 2 and 4; gates_pass = 1 when there is none.
Stems: those of demucs_stems.py when --stems is given and the file exists; otherwise Demucs on the zone alone.

    python zone_gates.py --clips <clips CSV> --out <measure folder> [--stems <folder of demucs_stems.py>]
"""

import argparse
import gc
import itertools
import sys
from pathlib import Path

import numpy as np

# common.py, demucs_stems.py and zone_common.py are in 13_metrics
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "13_metrics"))
import common as C  # noqa
from demucs_stems import stem_file  # noqa

# ---- settings
SR = 44100
SR_STEMS = 16000  # rate of the stems written by demucs_stems.py
ENTRY_JUMP_DB = 1.0  # gate 1
DIP_DB, DIP_MIN_S = -20.0, 0.15  # gate 2
DIP_WIN_S, DIP_STEP_S = 0.1, 0.025
DIP_BEFORE_S, DIP_AFTER_S = 0.5, 0.25
EXIT_SPAN_S, EXIT_MIN_AFTER_S = 2.0, 0.5  # gate 3
VOICE_DB, VOICE_MIN_S = -15.0, 1.0  # gate 4
VOICE_SKIP_START_S, VOICE_SKIP_END_S = 0.5, 0.6
VOICE_MIN_ZONE_S = 2.5  # a hard cut or a very short zone has no voice gate
REF_A_START_S, REF_A_WIN_S, REF_A_STEP_S = 2.0, 0.5, 0.25
THREADS = 3


def db(x):
    return float(10 * np.log10(np.mean(np.square(x.astype(np.float64))) + 1e-12))


def level_gates(mix, zone_start, zone_end):
    """Gates 1 to 3 on the mono mix at 44.1 kHz."""
    duration = len(mix) / SR
    part = lambda t0, t1: C.cut(mix, SR, t0, t1)  # noqa
    # the level of A just before the zone is the yardstick of the drop-out gate
    starts = np.arange(REF_A_START_S, max(zone_start - 1.0, REF_A_START_S + 1.0), REF_A_STEP_S)
    level_a = float(np.median([db(part(t, t + REF_A_WIN_S)) for t in starts]))
    # gate 1: a jump of level when the generated music starts
    entry = round(
        db(part(zone_start, zone_start + 1.0)) - db(part(zone_start - 1.0, zone_start)), 1
    )
    # gate 2 (drop-out): the longest run of windows far under the level of A, in and around the zone
    run = longest = 0
    for t in np.arange(
        max(0.0, zone_start - DIP_BEFORE_S),
        min(duration - DIP_WIN_S, zone_end + DIP_AFTER_S),
        DIP_STEP_S,
    ):
        run = run + 1 if db(part(t, t + DIP_WIN_S)) - level_a < DIP_DB else 0
        longest = max(longest, run)
    # gate 3 (value only): the jump of level when the real B takes over
    exit_jump = None
    if duration - zone_end >= EXIT_MIN_AFTER_S:
        exit_jump = abs(
            round(
                db(part(zone_end, min(duration, zone_end + EXIT_SPAN_S)))
                - db(part(zone_end - EXIT_SPAN_S, zone_end)),
                2,
            )
        )
    return dict(
        gate_entry_jump_db=abs(entry),
        gate_dip_s=round(longest * DIP_STEP_S, 3),
        gate_exit_jump_db=exit_jump,
    )


def voice_gate(vocals, mix, sr, t0, t1):
    """Gate 4: longest time the vocals stem stays at -15 dB or more under the mix, between t0 and t1."""
    v, m = vocals[int(t0 * sr) : int(t1 * sr)], mix[int(t0 * sr) : int(t1 * sr)]
    ratio = np.array(
        [db(v[i : i + sr]) - db(m[i : i + sr]) for i in range(0, max(1, len(m) - sr), sr // 2)]
    )
    loud = ratio >= VOICE_DB
    longest = max((len(list(group)) for flag, group in itertools.groupby(loud) if flag), default=0)
    return dict(
        gate_voice_s=longest * 0.5,
        gate_voice_peak_db=round(float(ratio.max()), 1) if len(ratio) else None,
    )


class ZoneSeparator:
    """Demucs on the zone alone; loaded only when a clip has no stems."""

    def __init__(self):
        self.model = None

    def __call__(self, stereo, zone_start, zone_end):
        import torch
        import demucs.api

        if self.model is None:
            torch.set_num_threads(THREADS)
            self.model = demucs.api.Separator(
                model="htdemucs", device="cpu", shifts=1, overlap=0.25
            )
        zone = torch.tensor(
            stereo[
                int((zone_start + VOICE_SKIP_START_S) * SR) : int(
                    (zone_end - VOICE_SKIP_END_S) * SR
                )
            ].T.copy()
        )
        _, stems = self.model.separate_tensor(zone, SR)
        return stems["vocals"].mean(0).numpy(), zone.mean(0).numpy()


def measure(clip, stems, separate):
    stereo = C.decode(clip["file"], SR, mono=False)
    mix = stereo.mean(1)
    zone_start, zone_end = clip["zone_start"], min(clip["zone_end"], len(mix) / SR)
    v = level_gates(mix, zone_start, zone_end)
    # gate 4: stems of the whole clip when they exist (cheap), otherwise Demucs on the zone as the full system does
    if zone_end - zone_start < VOICE_MIN_ZONE_S:
        v.update(gate_voice_s=0.0, gate_voice_peak_db=None)
    elif stems is not None:
        full = sum(stems[k].astype(np.float32) for k in ("drums", "bass", "other", "vocals"))
        v.update(
            voice_gate(
                stems["vocals"].astype(np.float32),
                full,
                SR_STEMS,
                zone_start + VOICE_SKIP_START_S,
                zone_end - VOICE_SKIP_END_S,
            )
        )
    else:
        vocals, zone_mix = separate(stereo, zone_start, zone_end)
        v.update(voice_gate(vocals, zone_mix, SR, 0.0, len(zone_mix) / SR))
    # the exit jump is left out of "pass": without the real B next to it, it has no threshold
    refusals = [
        v["gate_dip_s"] >= DIP_MIN_S,
        v["gate_entry_jump_db"] > ENTRY_JUMP_DB,
        v["gate_voice_s"] >= VOICE_MIN_S,
    ]
    v.update(gates_failures=int(sum(refusals)), gates_pass=int(not any(refusals)))
    return v


def main():
    p = C.common_args(argparse.ArgumentParser(description=__doc__.splitlines()[0]))
    p.add_argument("--stems", default=None, help="folder written by demucs_stems.py (optional)")
    p.add_argument(
        "--memory-level",
        type=int,
        default=C.MEMORY_LEVEL_DEFAULT,
        help="wait while the free-memory level of macOS is under this value",
    )
    a = p.parse_args()
    store = C.ResultsFile(a.out, "gates", dict(method=__doc__.strip()))
    separate = ZoneSeparator()
    n = 0
    for clip in C.selected(C.read_clips(a.clips), a):
        if store.done(clip["id"]) or (a.limit is not None and n >= a.limit):
            continue
        stems = None
        if a.stems and stem_file(a.stems, clip["id"]).exists():
            stems = np.load(stem_file(a.stems, clip["id"]))
        else:
            # Demucs is about to run: do not load it while memory is low
            C.wait_for_memory(a.memory_level)
        store.put(clip["id"], measure(clip, stems, separate))
        n += 1
        gc.collect()
        C.log("gates", clip["id"], journal=a.journal)


if __name__ == "__main__":
    main()
