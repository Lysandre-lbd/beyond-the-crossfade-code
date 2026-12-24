"""What is measured on each generated zone and on each passage of real music, for the tables of zone_describe.py.

  list      the renders and the real passages -> items.json. Real music: for every song used as A or B, the drums, bass and
            "other" stems summed, cut into passages as long as the median zone, from 5 s after the start to 5 s before the end;
            a passage more than 15 dB under the median level of its song is dropped. The passages of a song go in turn to the
            "reference" half and to the control half, written "witness" (measured like a system);
  mert      MERT-v1-95M frames of each item (15 per second) -> <id>.mert.npy; key and tempo (essentia) -> keys_tempo.json;
  clap      LAION-CLAP-Music embeddings of 10 s slices every 1 s -> <id>.clap.npy;
  audiobox  Audiobox production quality (PQ) of each item that has none in --known-pq -> audiobox.json.
CPU, one item at a time, resumable. Environments: see README.md.
Renders table (CSV): clip_id, file, zone_start_s, zone_end_s, pair (<songA>-<songB>), system. Songs: the song folders of 00_data.

    python zone_embed.py list --renders <CSV> --songs <songs folder> --work <folder>
    python zone_embed.py mert --work <folder>
    python zone_embed.py clap --work <folder>
    python zone_embed.py audiobox --work <folder> [--known-pq <measure file> ...]
"""

import argparse
import csv
import gc
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa

# ---- settings
SR = 44100
SR_LIST = 8000  # the level of each passage is read at 8 kHz: enough for a level
SR_CLAP, SR_AUDIOBOX = 48000, 16000
STEMS = ("drums", "bass", "other")  # real music without the vocals, like the generated zone
SONG_EDGE_S = 5.0  # real passages stay 5 s away from the start and the end of the song
SILENCE_DB = 15.0  # a passage 15 dB under the median level of its song is dropped
MERT_KEEP_1_IN = 5  # 1 MERT frame in 5 (15 per second): enough for a covariance, 5 times less disk
CLAP_SLICE_S, CLAP_STEP_S, CLAP_BATCH = 10.0, 1.0, 8
MIN_KEY_AUDIO_S = 3  # no key or tempo under 3 s
CLAP_CKPT = ("lukewys/laion_clap", "music_audioset_epoch_15_esc_90.14.pt")
THREADS = 2


# ---- audio
def decode_part(path, sr, start=None, length=None):
    seek = ["-ss", f"{start:.4f}", "-t", f"{length:.4f}"] if start is not None else []
    cmd = (
        ["ffmpeg", "-v", "error"]
        + seek
        + ["-i", str(path), "-f", "f32le", "-ac", "1", "-ar", str(sr), "-"]
    )
    return np.frombuffer(
        subprocess.run(cmd, capture_output=True, check=True).stdout, dtype=np.float32
    ).copy()


def sum_of(parts):
    n = min(len(p) for p in parts)
    return sum(p[:n] for p in parts)


def item_audio(item, sr):
    """The zone of a render, or a real passage (sum of the three stems), mono."""
    if item["kind"] == "render":
        y = decode_part(item["file"], sr)
        return y[int(round(item["zone_start"] * sr)) : int(round(item["zone_end"] * sr))]
    return sum_of(
        [decode_part(f, sr, item["start"], item["end"] - item["start"]) for f in item["stems"]]
    )


def song_audio(stems, sr):
    return sum_of([decode_part(f, sr) for f in stems])


def embedding_file(work, item, what):
    return Path(work) / "emb" / f"{item['id'].replace('/', '__')}.{what}.npy"


def load_items(work):
    return json.load(open(Path(work) / "items.json"))


def save_json(data, path):
    # written to a temporary file first: a stopped run never leaves half a file
    tmp = Path(path).with_suffix(".tmp")
    json.dump(data, open(tmp, "w"), indent=0, ensure_ascii=False)
    os.replace(tmp, path)


# ---- list
def read_renders(table):
    table = Path(table)
    items = []
    for row in csv.DictReader(open(table, encoding="utf-8")):
        audio = Path(row["file"])
        song_a, song_b = row["pair"].split("-", 1)
        items.append(
            dict(
                id=row["clip_id"],
                kind="render",
                system=row["system"],
                pair=row["pair"],
                song_a=song_a,
                song_b=song_b,
                file=str(audio if audio.is_absolute() else table.parent / audio),
                zone_start=float(row["zone_start_s"]),
                zone_end=float(row["zone_end_s"]),
            )
        )
    return items


def real_passages(song, stems, passage_s):
    """Passages of one song that follow each other, quiet ones dropped, alternately "reference" and "witness" (the control half)."""
    y = song_audio(stems, SR_LIST)
    duration = len(y) / SR_LIST
    levels, t = [], SONG_EDGE_S
    while t + passage_s <= duration - SONG_EDGE_S:
        x = y[int(t * SR_LIST) : int((t + passage_s) * SR_LIST)]
        levels.append((t, 10 * np.log10(np.mean(x.astype(np.float64) ** 2) + 1e-12)))
        t += passage_s
    median = float(np.median([level for _, level in levels]))
    kept = [t for t, level in levels if level >= median - SILENCE_DB]
    return [
        dict(
            id=f"real/{song}/{k:02d}",
            kind="real",
            song=song,
            stems=stems,
            start=round(t, 3),
            end=round(t + passage_s, 3),
            half="reference" if k % 2 == 0 else "witness",
        )
        for k, t in enumerate(kept)
    ]


def make_list(a):
    items = read_renders(a.renders)
    passage_s = round(float(np.median([i["zone_end"] - i["zone_start"] for i in items])), 2)
    songs = sorted({s for i in items for s in (i["song_a"], i["song_b"])})
    for song in songs:
        stems = [str(Path(a.songs) / song / "stems" / f"{k}.flac") for k in STEMS]
        items += real_passages(song, stems, passage_s)
    Path(a.work).mkdir(parents=True, exist_ok=True)
    save_json(
        dict(
            passage_s=passage_s,
            songs=songs,
            song_stems={
                s: [str(Path(a.songs) / s / "stems" / f"{k}.flac") for k in STEMS] for s in songs
            },
            items=items,
        ),
        Path(a.work) / "items.json",
    )
    real = [i for i in items if i["kind"] == "real"]
    print(
        len(items) - len(real),
        "renders;",
        len(songs),
        "songs;",
        sum(i["half"] == "reference" for i in real),
        "reference passages,",
        sum(i["half"] == "witness" for i in real),
        "control passages of",
        passage_s,
        "s",
    )


# ---- MERT frames, key and tempo
def key_and_tempo(es_key, es_rhythm, y):
    if len(y) < MIN_KEY_AUDIO_S * SR:
        return dict(key=None, mode=None, strength=None, tempo=None)
    key, mode, strength = es_key(y.astype(np.float32))
    try:
        tempo = float(es_rhythm(y.astype(np.float32))[0])
    except Exception:
        tempo = None
    return dict(key=key, mode=mode, strength=float(strength), tempo=tempo)


def run_mert(a):
    import mert_measures as M

    data = load_items(a.work)
    path = Path(a.work) / "keys_tempo.json"
    local = json.load(open(path)) if path.exists() else dict(songs={}, items={})
    (Path(a.work) / "emb").mkdir(parents=True, exist_ok=True)
    mert = M.Mert()
    es_key = mert.es.KeyExtractor(sampleRate=SR)
    es_rhythm = mert.es.RhythmExtractor2013(method="degara")
    for song in data["songs"]:  # key and tempo of each whole song (stems without vocals)
        if song not in local["songs"]:
            C.wait_for_memory()
            local["songs"][song] = key_and_tempo(
                es_key, es_rhythm, song_audio(data["song_stems"][song], SR)
            )
            save_json(local, path)
    todo = [i for i in data["items"] if a.only is None or i["id"] in a.only]
    for n, item in enumerate(todo, 1):
        out = embedding_file(a.work, item, "mert")
        if out.exists() and item["id"] in local["items"]:
            continue
        C.wait_for_memory()
        y = item_audio(item, SR)
        if not out.exists():
            _, frames = mert.frames(y)
            np.save(out, frames[::MERT_KEEP_1_IN].astype(np.float16))
        local["items"][item["id"]] = dict(
            key_and_tempo(es_key, es_rhythm, y), duration_s=round(len(y) / SR, 2)
        )
        save_json(local, path)
        if n % 10 == 0:
            C.log("mert", n, "/", len(todo), item["id"])


# ---- CLAP slices
def clap_slices(model, torch, y48):
    """Normalised CLAP embeddings of 10 s slices every 1 s (at least one slice)."""
    n, step = int(CLAP_SLICE_S * SR_CLAP), int(CLAP_STEP_S * SR_CLAP)
    starts = list(range(0, max(len(y48) - n, 0) + 1, step)) or [0]
    slices = [y48[s : s + n] for s in starts]
    out = []
    with torch.no_grad():
        for i in range(0, len(slices), CLAP_BATCH):
            batch = slices[i : i + CLAP_BATCH]
            longest = max(len(x) for x in batch)
            b = np.stack(
                [np.pad(x, (0, longest - len(x))) if len(x) < longest else x for x in batch]
            )
            out.append(
                model.get_audio_embedding_from_data(x=b.astype(np.float32), use_tensor=False)
            )
    E = np.concatenate(out)
    return E / np.linalg.norm(E, axis=1, keepdims=True)


def run_clap(a):
    import torch

    torch.set_num_threads(THREADS)
    torch.backends.mps.is_available = lambda: False  # keep the GPU free
    import laion_clap
    from huggingface_hub import hf_hub_download

    items = [i for i in load_items(a.work)["items"] if a.only is None or i["id"] in a.only]
    todo = [i for i in items if not embedding_file(a.work, i, "clap").exists()]
    if not todo:
        return
    C.wait_for_memory()
    model = laion_clap.CLAP_Module(enable_fusion=False, amodel="HTSAT-base")
    model.load_ckpt(ckpt=hf_hub_download(*CLAP_CKPT))
    model.eval()
    (Path(a.work) / "emb").mkdir(parents=True, exist_ok=True)
    for n, item in enumerate(todo, 1):
        C.wait_for_memory()
        np.save(
            embedding_file(a.work, item, "clap"),
            clap_slices(model, torch, item_audio(item, SR_CLAP)).astype(np.float32),
        )
        gc.collect()
        if n % 10 == 0:
            C.log("clap", n, "/", len(todo), item["id"])


# ---- Audiobox PQ
def known_pq(files):
    """PQ of the zone already measured by audiobox_measure.py: {clip_id: ab_PQ_Z}."""
    known = {}
    for f in files or []:
        d = json.load(open(f))
        for cid, v in (d.get("values") or d.get("valeurs") or {}).items():
            if v.get("ab_PQ_Z") is not None:
                known[cid] = v["ab_PQ_Z"]
    return known


def run_audiobox(a):
    import torch

    torch.set_num_threads(THREADS)
    torch.backends.mps.is_available = lambda: False  # the package would pick the GPU by default
    from audiobox_aesthetics.infer import initialize_predictor

    path = Path(a.work) / "audiobox.json"
    store = json.load(open(path)) if path.exists() else dict(values={})
    known = known_pq(a.known_pq)
    items = [i for i in load_items(a.work)["items"] if a.only is None or i["id"] in a.only]
    todo = [i for i in items if i["id"] not in known and i["id"] not in store["values"]]
    if not todo:
        return
    C.wait_for_memory()
    predictor = initialize_predictor()
    for n, item in enumerate(todo, 1):
        C.wait_for_memory()
        y = item_audio(item, SR_AUDIOBOX)
        r = predictor.forward(
            [{"path": torch.tensor(y).float().unsqueeze(0), "sample_rate": SR_AUDIOBOX}]
        )[0]
        store["values"][item["id"]] = {f"ab_{axis}": float(v) for axis, v in r.items()}
        save_json(store, path)
        gc.collect()
        if n % 10 == 0:
            C.log("audiobox", n, "/", len(todo), item["id"])


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("command", choices=["list", "mert", "clap", "audiobox"])
    p.add_argument(
        "--work",
        required=True,
        help="folder for items.json, emb/, keys_tempo.json, audiobox.json (holds audio features: not shipped)",
    )
    p.add_argument("--renders", help="list: CSV of renders")
    p.add_argument("--songs", help="list: folder of song folders (00_data)")
    p.add_argument(
        "--known-pq",
        nargs="*",
        help="audiobox: measure files that already hold ab_PQ_Z for the renders",
    )
    p.add_argument(
        "--only", nargs="*", default=None, help="measure only these item ids (for a quick check)"
    )
    a = p.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    {"list": make_list, "mert": run_mert, "clap": run_clap, "audiobox": run_audiobox}[a.command](a)


if __name__ == "__main__":
    main()
