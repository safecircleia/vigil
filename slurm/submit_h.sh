#!/bin/bash
# The round after round 5: the round-5 items plus the shared Horizon dataset (messages JSONL with meta).
# Per design: builds items from the Horizon file, merges them with the round-5 items, trains once per seed, then
# scores every run on the validation file (thresholds fitted there) and on each test set given.
# choice8 runs are scored with the benign-gated rule (argmax) and with the original threshold rule; noul7 with threshold only.
# Usage: TESTS="name:path ..." slurm/submit_h.sh <run-prefix> <round5-items-stem> <horizon-jsonl> <seed>...
# Env: BASE_REVISION (required); TESTS (required, space-separated name:path pairs);
#      VAL (validation file, default data/xgen/mixed-val-g.jsonl: none of the phi-val or smol-val rows);
#      DESIGNS (default choice8, the design that ships); MAX_ROWS (default 1000000: score every row of each file);
#      EVAL_MAX_LEN (default 512: the window the export uses, so thresholds are fitted as the app reads).
# Every input is checked before the first sbatch, so a missing file submits nothing.
# Runs are named experiments/<run-prefix><seed>-<design>[-<gate>-<set>].
set -euo pipefail
if (( $# < 4 )); then
  echo "usage: TESTS='name:path ...' $0 <run-prefix> <round5-items-stem> <horizon-jsonl> <seed>..." >&2
  exit 2
fi
: "${BASE_REVISION:?set BASE_REVISION to the pinned base model commit sha}"
: "${TESTS:?set TESTS to space-separated name:path pairs}"
prefix=$1; stem=$2; horizon=$3; shift 3
VAL="${VAL:-data/xgen/mixed-val-g.jsonl}"
MAX_ROWS="${MAX_ROWS:-1000000}"
EVAL_MAX_LEN="${EVAL_MAX_LEN:-512}"
read -ra TEST_SETS <<< "$TESTS"
DESIGN_LIST="${DESIGNS:-choice8}"

missing=()
for ts in "${TEST_SETS[@]}"; do
  [[ "$ts" == *:* ]] || { echo "test set must be name:path, got '$ts'" >&2; exit 2; }
  [ -f "${ts#*:}" ] || missing+=("${ts#*:}")
done
for f in "$horizon" "$VAL"; do
  [ -f "$f" ] || missing+=("$f")
done
for d in $DESIGN_LIST; do
  [ -f "data/items/$stem-$d.pt" ] || missing+=("data/items/$stem-$d.pt")
done
if (( ${#missing[@]} )); then
  printf 'missing input: %s\n' "${missing[@]}" >&2
  exit 1
fi

sb() { # sbatch --parsable, retried: Slurm here sometimes calls a long but valid chain "circular"
  local id attempt
  for attempt in 1 2 3 4 5; do
    if id=$(sbatch --parsable "$@" | grep -E '^[0-9]+'); then echo "${id%%;*}"; return; fi
    echo "sbatch failed, attempt $attempt of 5" >&2
  done
  return 1
}

for d in $DESIGN_LIST; do
  gates="threshold"; [ "$d" = noul7 ] || gates="argmax threshold"
  pre=$(sb -p cpu --export=ALL,INPUT="$horizon",NAME="$prefix-hz-$d",DESIGN="$d",TRAIN_CONVERSATIONS=0,SOURCE_TAG=hz,BASE_REVISION="$BASE_REVISION" slurm/preprocess.sbatch)
  mg=$(sb -p cpu --dependency=afterok:"$pre" --export=ALL,FILES="data/items/$stem-$d.pt+data/items/$prefix-hz-$d.pt",OUT="data/items/$prefix-$d.pt" slurm/merge.sbatch)
  for seed in "$@"; do
    run="$prefix$seed"
    tr=$(sb -p gpu --dependency=afterok:"$mg" --export=ALL,ITEMS="data/items/$prefix-$d.pt",OUT="experiments/$run-$d",EPOCHS=2,SEED="$seed",BASE_REVISION="$BASE_REVISION" slurm/train.sbatch)
    for gate in $gates; do
      ev=$(sb -p gpu --dependency=afterok:"$tr" --export=ALL,MODEL="experiments/$run-$d",EVAL="$VAL",OUT="experiments/$run-$d-$gate-val",DESIGN="$d",MAX_FA=0.02,RULE=greedy,GATE="$gate",MAX_ROWS="$MAX_ROWS",MAX_LEN="$EVAL_MAX_LEN" slurm/evaluate.sbatch)
      ids="train=$tr val=$ev"
      for ts in "${TEST_SETS[@]}"; do
        t=${ts%%:*}; file=${ts#*:}
        j=$(sb -p gpu --dependency=afterok:"$ev" --export=ALL,MODEL="experiments/$run-$d",EVAL="$file",THRESHOLDS="experiments/$run-$d-$gate-val/report.json",OUT="experiments/$run-$d-$gate-$t",DESIGN="$d",GATE="$gate",MAX_ROWS="$MAX_ROWS",MAX_LEN="$EVAL_MAX_LEN" slurm/evaluate.sbatch)
        ids="$ids $t=$j"
      done
      echo "$run/$d/$gate: $ids"
    done
  done
done
