#!/bin/bash
# Measures of 13_metrics on the study excerpts (Audiobox; hand-made signal measures then MERT FAD/KAD; the judge), then the merge.
# Usage: run_measures.sh <excerpts.csv from make_excerpts.py> <output folder> <reference audio folder> <judge code folder> <judge weights>
#   PY_MAIN   python with essentia, librosa, torch, transformers (default: python3)
#   PY_MODELS python with audiobox_aesthetics (default: PY_MAIN)
#   SEQUENTIAL=1 runs the three branches one after the other (same numbers, less memory)
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"; M="$HERE/../13_metrics"
CLIPS="$1"; OUT="$2"; REF="$3"; JCODE="$4"; JW="$5"
PY_MAIN="${PY_MAIN:-python3}"; PY_MODELS="${PY_MODELS:-$PY_MAIN}"
mkdir -p "$OUT/measures"; L="$OUT/measures.log"; j() { echo "$(date '+%d/%m %H:%M:%S') $*" >> "$L"; }
# Each branch is independent (one results file per family); in parallel by default.
branch() { if [ "${SEQUENTIAL:-0}" = 1 ]; then "$@"; else "$@" & fi; }
audiobox() { "$PY_MODELS" "$M/audiobox_measure.py" --clips "$CLIPS" --out "$OUT/measures" >> "$OUT/m_audiobox.log" 2>&1; j "audiobox: code $?"; }
handmade_then_mert() { "$PY_MAIN" "$M/handmade_measures.py" --clips "$CLIPS" --out "$OUT/measures" >> "$OUT/m_handmade.log" 2>&1; j "handmade: code $?"
  "$PY_MAIN" "$M/mert_measures.py" --clips "$CLIPS" --out "$OUT/measures" --reference "$REF" >> "$OUT/m_mert.log" 2>&1; j "mert: code $?"; }
judge() { "$PY_MAIN" "$M/judge_measure.py" --clips "$CLIPS" --out "$OUT/measures" --judge-code "$JCODE" --weights "$JW" --cache "$OUT/judge_cache" >> "$OUT/m_judge.log" 2>&1; j "judge: code $?"; }
branch audiobox; branch handmade_then_mert; branch judge
wait
"$PY_MAIN" "$HERE/merge_measures.py" "$OUT/measures" "$OUT/measures.json" >> "$L" 2>&1; j "merge: code $?"
