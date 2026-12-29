#!/bin/bash
# Vigil vs Horizon on one row set: build it, score Vigil (3 seeds, GPU) and both Horizon INT8 models (CPU, sharded),
# time both systems on one exclusive node, then score everything with the same metric code.
set -euo pipefail
# The two Horizon .litertlm files to compare; the jobs inherit both (--export=ALL).
: "${HZ_BASELINE_MODEL:?set HZ_BASELINE_MODEL to a Horizon .litertlm file}"
: "${HZ_FOCUS_MODEL:?set HZ_FOCUS_MODEL to the Horizon .litertlm file to compare with it}"
SHARDS=${SHARDS:-8}
b=$(sbatch --parsable --export=ALL,STEP=build slurm/bench.sbatch)
deps=""
for run in b1-choice8 b2-choice8 b3-choice8; do
  deps+=":$(sbatch --parsable --dependency=afterok:$b --export=ALL,STEP=vigil,RUN=$run slurm/bench.sbatch)"
done
for t in baseline focus; do
  m=$([ "$t" = baseline ] && echo "$HZ_BASELINE_MODEL" || echo "$HZ_FOCUS_MODEL")
  for s in $(seq 0 $((SHARDS - 1))); do
    deps+=":$(sbatch --parsable --dependency=afterok:$b --export=ALL,STEP=horizon,TAG=$t,MODEL=$m,SHARD=$s,SHARDS=$SHARDS slurm/bench.sbatch)"
  done
done
deps+=":$(sbatch --parsable --exclusive --dependency=afterok:$b --export=ALL,STEP=latency slurm/bench.sbatch)"
sc=$(sbatch --parsable --dependency=afterok$deps --export=ALL,STEP=score slurm/bench.sbatch)
echo "build $b  score $sc  (all: afterok$deps)"
