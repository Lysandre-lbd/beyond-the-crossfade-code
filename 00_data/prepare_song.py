"""Prepare one song: decode it, split it into four stems, find its beats and sections, and write its card.

Writes work/songs/<song_id>/ (stems/, beats.npz, sections.json, song.json, preparation.json; format in CONVENTIONS.md).
Each output is skipped when it already exists; --force redoes everything.

Usage:
  python prepare_song.py <audio file> --id <song_id> [--genre ... --other ... --bass ... --drums ...]
                         [--allin1 <allin1-mlx executable> | --no-sections]      (all options: --help)
"""

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent

# ---- settings
SR = 44100  # decode rate, and the rate htdemucs works at
STEMS = ("drums", "bass", "other", "vocals")
DEMUCS_MODEL = "htdemucs"
DEMUCS_SHIFTS = 1  # one random time shift (0 to 0.5 s) of the input, undone on the output
DEMUCS_OVERLAP = 0.25  # overlap of the 7.8 s segments
DEMUCS_SEED = 0  # random.seed(0), torch.manual_seed(0) before each song
BEAT_THIS_CHECKPOINT = "final0"
BEAT_THIS_DBN = False  # no DBN post-processing
ALLIN1_STEM_ORDER = ("bass", "drums", "other", "vocals")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("audio", type=Path, help="the song (any format ffmpeg reads)")
    p.add_argument("--id", required=True, help="short lower-case key, e.g. song18")
    for k in ("title", "artist", "genre", "other", "bass", "drums"):
        p.add_argument(f"--{k}", default=None)
    p.add_argument(
        "--trim-start-s",
        type=float,
        default=None,
        help="cut the stems here (a non-musical intro), after separation",
    )
    p.add_argument("--trim-end-s", type=float, default=None)
    p.add_argument("--device", default=None, help="cpu or mps (default: mps if available)")
    p.add_argument("--threads", type=int, default=None, help="torch CPU threads")
    p.add_argument(
        "--demucs-call",
        choices=("api", "raw"),
        default=None,
        help="api = demucs.api.Separator (default); raw = apply_model called directly",
    )
    p.add_argument(
        "--beats-input",
        choices=("stems", "mix"),
        default=None,
        help="stems = Beat This on the stem sum (default); mix = on the decoded file",
    )
    p.add_argument(
        "--allin1",
        type=Path,
        default=None,
        help="the allin1-mlx executable (it lives in its own environment)",
    )
    p.add_argument(
        "--no-sections",
        action="store_true",
        help="skip All-In-One (sections.json is then missing; steps that need it say so)",
    )
    p.add_argument("--songs-dir", type=Path, default=ROOT / "work" / "songs")
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def song_card_and_variant(args):
    """The card (song.json) and the preparation variant, from the command line."""
    known = {}  # no stored defaults: every field of the card comes from the command line
    prep = dict(known.get("preparation", {}))
    card = dict(
        id=args.id,
        title=known.get("title", args.id),
        artist=known.get("artist", ""),
        genre=known.get("genre", ""),
        instruments=dict(known.get("instruments", {"other": "", "bass": "", "drums": ""})),
    )
    for k in ("title", "artist", "genre"):
        if getattr(args, k) is not None:
            card[k] = getattr(args, k)
    for k in ("other", "bass", "drums"):
        if getattr(args, k) is not None:
            card["instruments"][k] = getattr(args, k)
    variant = dict(
        demucs_call=args.demucs_call or prep.get("demucs_call") or "api",
        beats_input=args.beats_input or prep.get("beats_input") or "stems",
        trim_start_s=(
            args.trim_start_s if args.trim_start_s is not None else prep.get("trim_start_s")
        ),
        trim_end_s=args.trim_end_s if args.trim_end_s is not None else prep.get("trim_end_s"),
    )
    if not card["genre"] or not all(card["instruments"].values()):
        print(
            "warning: no genre or instrument text for this song; the pair model and the repaint need them (--genre --other --bass --drums)",
            flush=True,
        )
    return card, variant


def decode(audio, wav):
    """44.1 kHz stereo PCM 16, the whole file."""
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-i",
            str(audio),
            "-vn",
            "-ac",
            "2",
            "-ar",
            str(SR),
            "-c:a",
            "pcm_s16le",
            str(wav),
        ],
        check=True,
    )


def separate(wav, device, call):
    """Four stems of the whole file. 'api' normalises the input by its mono mix; 'raw' gives it to apply_model as it is."""
    import torch

    y, sr = sf.read(wav, dtype="float32", always_2d=True)
    assert sr == SR, sr
    if call == "api":
        import demucs.api

        sep = demucs.api.Separator(
            model=DEMUCS_MODEL, device=device, shifts=DEMUCS_SHIFTS, overlap=DEMUCS_OVERLAP
        )
        random.seed(DEMUCS_SEED)  # after the model is built, right before separating
        torch.manual_seed(DEMUCS_SEED)
        _, st = sep.separate_tensor(torch.from_numpy(np.ascontiguousarray(y.T)), SR)
        return {k: np.clip(v.cpu().numpy().T, -1, 1) for k, v in st.items()}
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    model = get_model(DEMUCS_MODEL).to(device).eval()
    random.seed(DEMUCS_SEED)
    torch.manual_seed(DEMUCS_SEED)
    with torch.no_grad():
        out = apply_model(
            model,
            torch.from_numpy(y.T.copy())[None].to(device),
            shifts=DEMUCS_SHIFTS,
            split=True,
            overlap=DEMUCS_OVERLAP,
            progress=False,
        )[0]
    out = out.cpu().numpy()
    return {k: np.clip(out[i].T, -1, 1) for i, k in enumerate(model.sources)}


def write_stems(stems, stem_dir, trim_start_s, trim_end_s):
    """FLAC PCM 16; a trim is applied after separation, to the sample."""
    stem_dir.mkdir(parents=True, exist_ok=True)
    for k in STEMS:
        sf.write(stem_dir / f"{k}.flac", stems[k], SR, subtype="PCM_16")
    if trim_start_s or trim_end_s:
        for k in STEMS:
            x, _ = sf.read(stem_dir / f"{k}.flac", dtype="int16", always_2d=True)
            i0 = int(round((trim_start_s or 0.0) * SR))
            i1 = int(round(trim_end_s * SR)) if trim_end_s else len(x)
            sf.write(stem_dir / f"{k}.flac", x[i0:i1], SR, subtype="PCM_16")


def read_stems(stem_dir):
    """The four stems as float32, cut to the shortest one."""
    st = {k: sf.read(stem_dir / f"{k}.flac", dtype="float32", always_2d=True)[0] for k in STEMS}
    n = min(len(v) for v in st.values())
    return {k: v[:n] for k, v in st.items()}


def find_beats(stem_dir, wav, device, beats_input):
    """Beat This: 'stems' = on the mono sum of the stems (float64); 'mix' = on the decoded file (float32)."""
    if beats_input == "stems":
        from beat_this.inference import Audio2Beats

        st = read_stems(stem_dir)
        beats, downs = Audio2Beats(
            checkpoint_path=BEAT_THIS_CHECKPOINT, device=device, dbn=BEAT_THIS_DBN
        )(sum(st.values()).mean(1), SR)
        return np.array([float(v) for v in beats]), np.array([float(v) for v in downs])
    from beat_this.inference import File2Beats

    beats, downs = File2Beats(
        checkpoint_path=BEAT_THIS_CHECKPOINT, device=device, dbn=BEAT_THIS_DBN
    )(str(wav))
    return np.asarray(beats, np.float32), np.asarray(downs, np.float32)


def find_sections(stem_dir, song_id, allin1_exe):
    """All-In-One on the stem mix; it is given the stems so that it does not separate again."""
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        (td / "stems").mkdir()
        mix = None
        for k in ALLIN1_STEM_ORDER:
            x, sr = sf.read(stem_dir / f"{k}.flac", dtype="float32", always_2d=True)
            sf.write(td / "stems" / f"{k}.wav", x, sr, subtype="PCM_16")
            mix = x if mix is None else mix[: min(len(mix), len(x))] + x[: min(len(mix), len(x))]
        sf.write(td / f"{song_id}.wav", np.clip(mix, -1, 1), sr, subtype="PCM_16")
        r = subprocess.run(
            [
                str(allin1_exe),
                str(td / f"{song_id}.wav"),
                "--stems-dir",
                str(td / "stems"),
                "-o",
                str(td / "out"),
                "--no-multiprocess",
            ],
            capture_output=True,
            text=True,
        )
        out = td / "out" / f"{song_id}.json"
        if not out.exists():
            raise RuntimeError("All-In-One failed: " + (r.stderr or r.stdout)[-400:])
        d = json.load(open(out))
    return dict(
        tool="All-In-One (MLX port)",
        bpm=d.get("bpm"),
        segments=[
            dict(start=float(g["start"]), end=float(g["end"]), label=g["label"])
            for g in d["segments"]
        ],
    )


def tool_versions():
    out = {}
    for mod in ("demucs", "beat_this", "torch", "numpy", "soundfile"):
        try:
            from importlib.metadata import version

            out[mod] = version(mod.replace("_", "-"))
        except Exception:
            out[mod] = "unknown"
    out["ffmpeg"] = subprocess.run(
        ["ffmpeg", "-version"], capture_output=True, text=True
    ).stdout.split("\n")[0]
    return out


def main():
    args = parse_args()
    import torch

    if args.threads:
        torch.set_num_threads(args.threads)
    device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    card, variant = song_card_and_variant(args)
    song_dir = args.songs_dir / args.id
    stem_dir = song_dir / "stems"
    if args.force and song_dir.exists():
        shutil.rmtree(song_dir)
    song_dir.mkdir(parents=True, exist_ok=True)
    timing = {}
    with tempfile.TemporaryDirectory() as td:
        wav = Path(td) / f"{args.id}.wav"
        need_wav = not all((stem_dir / f"{k}.flac").exists() for k in STEMS) or (
            variant["beats_input"] == "mix" and not (song_dir / "beats.npz").exists()
        )
        if need_wav:
            t0 = time.time()
            decode(args.audio, wav)
            timing["decode_s"] = round(time.time() - t0, 1)
        if not all((stem_dir / f"{k}.flac").exists() for k in STEMS):
            t0 = time.time()
            write_stems(
                separate(wav, device, variant["demucs_call"]),
                stem_dir,
                variant["trim_start_s"],
                variant["trim_end_s"],
            )
            timing["separate_s"] = round(time.time() - t0, 1)
        # beats are kept raw: each step rebuilds the grid (song_tables.py)
        if not (song_dir / "beats.npz").exists():
            if variant["beats_input"] == "mix" and (
                variant["trim_start_s"] or variant["trim_end_s"]
            ):
                raise SystemExit(
                    "--beats-input mix reads the untrimmed file: it cannot be used with a trim"
                )
            t0 = time.time()
            b, d = find_beats(stem_dir, wav, device, variant["beats_input"])
            np.savez(song_dir / "beats.npz", bt_beats=b, bt_downbeats=d)
            timing["beats_s"] = round(time.time() - t0, 1)
    if not (song_dir / "sections.json").exists() and not args.no_sections:
        if args.allin1 is None:
            print(
                "no --allin1 executable given: sections.json not written (use --no-sections to silence this)",
                flush=True,
            )
        else:
            t0 = time.time()
            json.dump(
                find_sections(stem_dir, args.id, args.allin1),
                open(song_dir / "sections.json", "w"),
                indent=1,
            )
            timing["sections_s"] = round(time.time() - t0, 1)
    json.dump(card, open(song_dir / "song.json", "w"), indent=1, ensure_ascii=False)
    json.dump(
        dict(
            source_file=args.audio.name,
            device=device,
            variant=variant,
            settings=dict(
                demucs_model=DEMUCS_MODEL,
                shifts=DEMUCS_SHIFTS,
                overlap=DEMUCS_OVERLAP,
                seed=DEMUCS_SEED,
                beat_this_checkpoint=BEAT_THIS_CHECKPOINT,
                dbn=BEAT_THIS_DBN,
            ),
            tools=tool_versions(),
            timing=timing,
        ),
        open(song_dir / "preparation.json", "w"),
        indent=1,
        ensure_ascii=False,
    )
    z = np.load(song_dir / "beats.npz")
    print(
        f"{args.id}: {len(z['bt_beats'])} beats, {len(z['bt_downbeats'])} downbeats, tempo {60 / np.median(np.diff(z['bt_beats'])):.1f} BPM; {timing}",
        flush=True,
    )


if __name__ == "__main__":
    sys.exit(main())
