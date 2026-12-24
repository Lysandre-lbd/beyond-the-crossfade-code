"""Word timestamps of each file of a medley folder (Whisper large-v3-turbo, MLX port, Apple Silicon; needs mlx-whisper).

Each file is transcribed twice, on the separated voice (read by the lyrics map) and on the full mix (the positive control of
the calibration). The transcriptions hold lyrics: they stay in work/.

    python transcribe.py <medley folder> [--language en] [<name> ...]     →  <medley folder>/words/<name>_voice.json, <name>_mix.json
    each file: {"text": ..., "words": [[word, start s, end s, probability], ...], "segments": [[start s, end s, text, ...], ...]}
"""

import json
import sys
import time
from pathlib import Path

MODEL = "mlx-community/whisper-large-v3-turbo"


def transcribe(path, language):
    import mlx_whisper

    r = mlx_whisper.transcribe(
        str(path),
        path_or_hf_repo=MODEL,
        word_timestamps=True,
        language=language,
        condition_on_previous_text=False,
        temperature=0.0,
        verbose=None,
    )
    words = [
        [
            m["word"].strip(),
            round(float(m["start"]), 2),
            round(float(m["end"]), 2),
            round(float(m.get("probability", 0)), 3),
        ]
        for s in r["segments"]
        for m in s.get("words", [])
    ]
    segments = [
        [
            round(float(s["start"]), 2),
            round(float(s["end"]), 2),
            s["text"].strip(),
            round(float(s.get("no_speech_prob", 0)), 3),
            round(float(s.get("avg_logprob", 0)), 3),
            round(float(s.get("compression_ratio", 0)), 2),
        ]
        for s in r["segments"]
    ]
    return dict(text=r["text"].strip(), words=words, segments=segments)


def main(folder, names, language="en"):
    folder = Path(folder)
    cfg = json.load(open(folder / "names.json"))
    names = names or list(cfg["records"]) + [cfg["medley"]]
    out = folder / "words"
    out.mkdir(parents=True, exist_ok=True)
    for name in names:
        for source, path in (
            ("voice", folder / "stems" / name / "vocals.flac"),
            ("mix", folder / "wav" / f"{name}.wav"),
        ):
            target = out / f"{name}_{source}.json"
            if target.exists():
                continue
            t0 = time.time()
            r = transcribe(path, language)
            json.dump(r, open(target, "w"), ensure_ascii=False, indent=0)
            print(
                f"{name} {source}: {len(r['words'])} words in {time.time() - t0:.0f} s", flush=True
            )


if __name__ == "__main__":
    args = sys.argv[1:]
    language = "en"
    if "--language" in args:
        i = args.index("--language")
        language = args[i + 1]
        del args[i : i + 2]
    main(args[0], args[1:], language)
