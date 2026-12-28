#!/bin/bash
# Vigil vs Horizon on one row set: build it, score Vigil (3 seeds, GPU) and both Horizon INT8 models (CPU, sharded),
# time both systems on one exclusive node, then score everything with the same metric code.
set -euo pipefail
HZ="${HZ_DIR:-$(dirname "$PWD")/horizon}/models"
SHARDS=${SHARDS:-8}
b=$(sbatch --parsable --export=ALL,STEP=build slurm/bench.sbatch)
deps=""
for run in b1-choice8 b2-choice8 b3-choice8; do
  deps+=":$(sbatch --parsable --dependency=afterok:$b --export=ALL,STEP=vigil,RUN=$run slurm/bench.sbatch)"
done
for t in baseline focus; do
  m=$([ "$t" = baseline ] && echo "$HZ/baseline-20260924/horizon-mobile-int8_q8_ekv1280.litertlm" || echo "$HZ/mobile-standard/horizon-mobile-int8_q8_ekv1280.litertlm")
  for s in $(seq 0 $((SHARDS - 1))); do
    deps+=":$(sbatch --parsable --dependency=afterok:$b --export=ALL,STEP=horizon,TAG=$t,MODEL=$m,SHARD=$s,SHARDS=$SHARDS slurm/bench.sbatch)"
  done
done
deps+=":$(sbatch --parsable --exclusive --dependency=afterok:$b --export=ALL,STEP=latency slurm/bench.sbatch)"
sc=$(sbatch --parsable --dependency=afterok$deps --export=ALL,STEP=score slurm/bench.sbatch)
echo "build $b  score $sc  (all: afterok$deps)"
