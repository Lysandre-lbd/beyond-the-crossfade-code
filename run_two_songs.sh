#!/bin/bash
# The whole chain on one pair of songs, with nobody in the loop.
#
#   SA3=<Stable Audio 3 MLX port, folder optimized/mlx> [AUDIOBOX_PY=<python with audiobox_aesthetics>] [PY=<python of the main environment>] \
#   ./run_two_songs.sh <A> <B> [--train 2000] [--songs work/songs] [--pairs work/pairs]
#
# Before: prepare both songs with 00_data/prepare_song.py (README, "Run it on your two songs").
# What it runs, in order, each step writing under <pairs>/<A>-<B>/:
#   10_choosing     the cut points: arrival in B, exits of A, each checked dry         choice.json
#   05_pair_model   with --train N: the short pair model (N steps of phase 1)          05_pair_model/model/
#   15_census       the driver, on this one pair: the full system at each exit kept    06_full_system/s<k>/
#                   (with the pair model when it was trained), the pretrained model    03_pretrained/s<k>/
#                   alone in the same gap, the pair model alone when it exists,        05_pair_model/s<k>/
#                   the three references,                                              02_baselines/
#                   then gates, duplicates, Audiobox quality and the render kept       <pairs>/<A>-<B>/census/
#   04_stems_only   the four montages of real stems (needs sections.json for both)     04_stems_only/
# Without AUDIOBOX_PY the renders are still gated and de-duplicated; only the ranking by production quality is skipped.
set -u
cd "$(dirname "$0")"
A="${1:?first song id}"; B="${2:?second song id}"; shift 2
STEPS=0; SONGS=work/songs; PAIRS=work/pairs
while [ $# -gt 0 ]; do case "$1" in
  --train) STEPS="$2"; shift 2;; --songs) SONGS="$2"; shift 2;; --pairs) PAIRS="$2"; shift 2;; *) echo "unknown option $1"; exit 2;; esac; done
PY="${PY:-python}"; : "${SA3:?set SA3 to the folder optimized/mlx of Stable Audio 3}"
KEY="$A-$B"; D="$PAIRS/$KEY"; mkdir -p "$D"
say() { echo "$(date '+%H:%M:%S') $*" | tee -a "$D/run.log"; }

say "cut points of $KEY"
"$PY" 10_choosing/choose.py --songs "$SONGS" --pair "$KEY" --out "$PAIRS" >> "$D/run.log" 2>&1 \
  || { say "no feasible exit for $KEY (see $D/choice.json): nothing is generated"; exit 1; }

MODEL=null
if [ "$STEPS" -gt 0 ]; then
  say "pair model, $STEPS steps"
  "$PY" 05_pair_model/prepare_data.py "$SONGS" "$A" "$B" "$D/05_pair_model/data" >> "$D/run.log" 2>&1 \
    && "$PY" 05_pair_model/train_pair_model.py encode "$SA3" "$D/05_pair_model/data" >> "$D/run.log" 2>&1 \
    && "$PY" 05_pair_model/train_pair_model.py train "$SA3" "$D/05_pair_model/data" "$D/05_pair_model/model" "$KEY" --steps "$STEPS" --phases 1 >> "$D/run.log" 2>&1 \
    || { say "training failed (see $D/05_pair_model/model/)"; exit 1; }
  MODEL="\"$(cat "$D/05_pair_model/model/model.txt")\""
fi

say "generation: full system, pretrained model alone$([ "$MODEL" != null ] && echo ', pair model alone'), references"
echo "{\"pairs\": [{\"key\": \"$KEY\", \"category\": \"own songs\", \"styles\": \"\", \"final_model\": $MODEL, \"pair_model\": $MODEL}]}" > "$D/pairs_file.json"
"$PY" 15_census/run_census.py --pairs-file "$D/pairs_file.json" --songs "$SONGS" --pairs "$PAIRS" --sa3 "$SA3" --out "$D/census" \
  ${AUDIOBOX_PY:+--audiobox-python "$AUDIOBOX_PY"} >> "$D/run.log" 2>&1
say "driver finished (code $?)"

if [ -f "$SONGS/$A/sections.json" ] && [ -f "$SONGS/$B/sections.json" ]; then
  say "montages of real stems (design 2)"
  EXIT_S="$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['exit_s'])" "$D/choice.json")"   # the first exit kept by 10_choosing
  "$PY" 04_stems_only/render_forms.py "$A" "$B" --exit-s "$EXIT_S" --songs-dir "$SONGS" --out "$D/04_stems_only" >> "$D/run.log" 2>&1; say "04_stems_only: code $?"
else
  say "04_stems_only skipped: sections.json is missing for one of the songs"
fi
say "done: $D"
