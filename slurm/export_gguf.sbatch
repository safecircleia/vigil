#!/bin/bash
#SBATCH --job-name=vigil_gguf
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/slurm/home/$USER/output/%j/terminal.out
# Exports a Vigil checkpoint to GGUF (f16 + Q8_0) with the full classifier head, and checks it against PyTorch.
# Needs llama.cpp with Laya support, which is NOT upstream: PR ggml-org/llama.cpp#29363 (closed, unmerged),
# fork Clauszy/llama.cpp @ ffc55c9, cloned to LLAMA_DIR.
# Usage: sbatch --export=ALL,MODEL=experiments/c1-choice8 slurm/export_gguf.sbatch
set -euo pipefail
exec 2>&1
export PATH="$HOME/.local/bin:$PATH"
cd /slurm/home/$USER/safecircle/vigil
MODEL="${MODEL:?set MODEL}"
LLAMA_DIR="${LLAMA_DIR:-/slurm/home/$USER/laya-llamacpp}"
OUT="${OUT:-$MODEL/gguf}"
VENV="$LLAMA_DIR/venv"
[ -d "$VENV" ] || uv venv "$VENV" --python 3.12
uv pip install --python "$VENV/bin/python" torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python "$VENV/bin/python" safetensors transformers numpy sentencepiece protobuf
uv pip install --python "$VENV/bin/python" -e "$LLAMA_DIR/gguf-py"
cmake -S "$LLAMA_DIR" -B "$LLAMA_DIR/build" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_CURL=OFF >/dev/null
cmake --build "$LLAMA_DIR/build" -j "${SLURM_CPUS_PER_TASK:-8}" --target llama-laya-cli llama-quantize
WORK="$(mktemp -d /tmp/vigil-gguf-XXXXXX)"
trap 'rc=$?; [ $rc -eq 0 ] && rm -rf "$WORK" || echo "FAILED rc=$rc, workdir kept: $WORK"' EXIT
"$VENV/bin/python" "$LLAMA_DIR/convert_hf_to_gguf.py" "$MODEL" --outtype f16 --outfile "$WORK/vigil-f16.gguf"
"$LLAMA_DIR/build/bin/llama-quantize" --token-embedding-type f16 --tensor-type 'type_emb\.weight=f16' \
  --tensor-type 'scorer\..*\.weight=f16' --tensor-type 'act_head\..*\.weight=f16' \
  "$WORK/vigil-f16.gguf" "$WORK/vigil-Q8_0.gguf" Q8_0
for v in f16 Q8_0; do
  echo "== verify $v"
  PYTHONPATH=. "$VENV/bin/python" scripts/verify_laya_gguf.py --cli "$LLAMA_DIR/build/bin/llama-laya-cli" \
    --gguf "$WORK/vigil-$v.gguf" --golden "$MODEL/litert/inference_golden.json" --spec "$MODEL/litert/vigil_spec.json" \
    --threads "${SLURM_CPUS_PER_TASK:-8}" --max-prob-diff "$([ $v = f16 ] && echo 0.02 || echo 0.05)" || echo "VERIFY $v FAILED"
done
mkdir -p "$OUT"
cp "$WORK"/*.gguf "$OUT"/
du -h "$OUT"/*.gguf
