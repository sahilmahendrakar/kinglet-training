#!/usr/bin/env bash
# Kinglet's one-step models from start to finish: the gate, the action model on its shortlists, the
# thresholds, and the test scores.
#
#   scripts/train_all.sh                  the shipped recipe (trained on one GPU with 48 GB)
#   SMOKE=1 DEVICE=cpu scripts/train_all.sh    the same steps with tiny random models on examples/
#
# Settings: DEVICE (cuda), RUNS (runs), TRAIN (data/train/round3), TEST (data/test).
set -euo pipefail
cd "$(dirname "$0")/.."
DEVICE=${DEVICE:-cuda}
if [ -n "${SMOKE:-}" ]; then
  RUNS=runs/smoke CONFIGS=configs/smoke TRAIN=examples/train TEST=examples/test BASE=d1-tiny DEV_FRAC=0.2 OPTIONS="4 6"
else
  RUNS=${RUNS:-runs} CONFIGS=configs TRAIN=${TRAIN:-data/train/round3} TEST=${TEST:-data/test} BASE=d1-2b DEV_FRAC=0.1 OPTIONS="16 32"
fi
GATE=$RUNS/gate ACTION=$RUNS/action EVAL=$RUNS/eval

# 1. the gate decision model
python -m kinglet.gate.run --config $CONFIGS/gate.yaml --out "$GATE" --device "$DEVICE" \
  --set "data.train=[$TRAIN]" --set "data.test=[$TEST]"

# 2. the moments the action model trains on, chosen with the gate
python scripts/action_examples.py --set "$TRAIN" --gate "$GATE" --dev-frac $DEV_FRAC --device "$DEVICE" --out "$RUNS/examples"

# 3. the action decision model
python -m kinglet.action.train --config $CONFIGS/action.yaml --out "$ACTION" --device "$DEVICE" \
  --set "data.train=[$TRAIN]" --set "data.test=[$TEST]" --set "shortlist.spec=bienc@$GATE" \
  --set "when.train_moments=$RUNS/examples/train.txt" --set "when.dev_moments=$RUNS/examples/dev.txt"

score() {  # the action model's decisions on SET, shown the gate's top K: score SET K FOLDER TAG [moment ids]
  python -m kinglet.evaluate --set "$1" --models "$BASE@$ACTION" --prefilter "bienc@$GATE:$2" --query heard \
    --device "$DEVICE" --out "$3" --tag "$4" ${5:+--moments-file "$5"}
}

# 4. the thresholds, fitted on the dev split
rows=()
for k in $OPTIONS; do
  score "$TRAIN" "$k" "$EVAL/dev-k$k" dev "$RUNS/examples/dev-all.txt"
  rows+=("$k=$EVAL/dev-k$k/$BASE-action-dev.decisions.jsonl")
done
python scripts/fit_thresholds.py --set "$TRAIN" --gate-rows "$RUNS/examples/gate-dev.decisions.jsonl" \
  --action-rows "${rows[@]}" --dev-frac $DEV_FRAC --out "$RUNS/thresholds.json"

# 5. the test set: strict per-word scoring, then every command from its first word to its end
K=${OPTIONS%% *}
python -m kinglet.evaluate --set "$TEST" --models "bienc@$GATE" --query heard --device "$DEVICE" --out "$EVAL/test" --tag test
score "$TEST" "$K" "$EVAL/test" test
python -m kinglet.system --set "$TEST" --gate-rows "$EVAL/test/bienc-gate-test.decisions.jsonl" \
  --action-rows "$EVAL/test/$BASE-action-test.decisions.jsonl" --settings "$RUNS/thresholds.json" --options "$K" \
  --out "$EVAL/test/strict.json"
python -m kinglet.end_to_end --set "$TEST" --gate "$GATE" --action "$ACTION" --base $BASE \
  --settings "$RUNS/thresholds.json" --options "$K" --device "$DEVICE" --out "$EVAL/test/end_to_end.json"
