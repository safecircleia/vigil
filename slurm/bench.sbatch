#!/bin/bash
#SBATCH --job-name=vigil_bench
#SBATCH --partition=gpuMin
#SBATCH --gres=gpu:nvidia_l4:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=slurm-%j.out
# One step of the Vigil vs Horizon benchmark (slurm/submit_bench.sh chains them). STEP=build|vigil|horizon|latency|score
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd "${VIGIL_DIR:-$SLURM_SUBMIT_DIR}"
export UV_PROJECT_ENVIRONMENT="${VENV:-.venv}"
B=experiments/bench
HZ="${HZ_DIR:-$(dirname "$SLURM_SUBMIT_DIR")/horizon}"
HZPY="$HZ/.venv/bin/python"
mkdir -p "$B"
case "${STEP:?set STEP}" in
  build)
    uv sync --frozen
    uv run python -m vigil.bench build --model-dir experiments/b1-choice8 --out "$B/set.jsonl" ;;
  vigil)  # accuracy only; timing comes from the latency step
    uv sync --frozen
    uv run python -m vigil.bench vigil --model-dir "experiments/$RUN" --set "$B/set.jsonl" --out "$B/vigil-$RUN.jsonl" --device cuda ;;
  horizon)  # CPU inference; the L4 node is used because the CPU partitions lack AVX
    "$HZPY" scripts/horizon_predict.py --horizon-dir "$HZ" --model "$MODEL" --set "$B/set.jsonl" \
      --out "$B/horizon-$TAG.$SHARD.jsonl" --shard "$SHARD" --shards "$SHARDS" ;;
  latency)  # both systems, same node, same CPUs, same rows, one after the other (run with --exclusive)
    uv sync --frozen --extra export
    WORK="$(mktemp -d "${TMPDIR:-/tmp}/vigil-bench-XXXXXX")"   # node-local: ONNX Runtime mmaps the external data (SIGBUS on NFS)
    trap 'rm -rf "$WORK"' EXIT
    cp -r experiments/b1-choice8 "$WORK/ckpt" && rm -rf "$WORK/ckpt/checkpoint_latest"
    uv run python scripts/export_onnx.py --model "$WORK/ckpt" --output "$WORK/ckpt/vigil.onnx"
    uv run python -m vigil.bench latency --model-dir "$WORK/ckpt" --onnx "$WORK/ckpt/vigil.onnx" --set "$B/set.jsonl" --out "$B/latency-vigil.json"
    for t in baseline focus; do
      m=$([ "$t" = baseline ] && echo "$HZ/models/baseline-20260924/horizon-mobile-int8_q8_ekv1280.litertlm" || echo "$HZ/models/mobile-standard/horizon-mobile-int8_q8_ekv1280.litertlm")
      "$HZPY" scripts/horizon_predict.py --horizon-dir "$HZ" --model "$m" --set "$B/set.jsonl" --out "$B/latency-horizon-$t.json" --latency
    done ;;
  score)
    uv sync --frozen
    for t in baseline focus; do cat "$B"/horizon-$t.*.jsonl > "$B/horizon-$t.jsonl"; done
    uv run python -m vigil.bench score --dir "$B" --vigil b1-choice8 b2-choice8 b3-choice8 \
      --thresholds experiments/b{1,2,3}-choice8-greedy-val/report.json --horizon baseline focus ;;
esac
