#!/bin/bash
#SBATCH --job-name=jev9b_eval
#SBATCH --partition=gpuUltra
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%j.out
# Zero-shot Vigil eval of autotrust/JEV-9B. Submit: sbatch --export=ALL,DESIGN=choice8 slurm/eval_jev.sbatch
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd "${VIGIL_DIR:-$SLURM_SUBMIT_DIR}"
export UV_PROJECT_ENVIRONMENT="${VENV:-.venv}"
uv sync --frozen
MODEL_DIR="${MODEL_DIR:-$HOME/models/JEV-9B}"
if [ ! -f "$MODEL_DIR/head.safetensors" ]; then
  uv run --frozen --with huggingface_hub python -c "
from huggingface_hub import snapshot_download
snapshot_download('autotrust/JEV-9B', local_dir='$MODEL_DIR', allow_patterns=['model-*.safetensors',
  'model.safetensors.index.json','config.json','tokenizer*','chat_template.jinja','adapter/*',
  'head.safetensors','judge_config.json','calibration.json'])"
fi
uv run --frozen --with peft python scripts/eval_jev.py --model-dir "$MODEL_DIR" --eval "${EVAL:-data/source/eval.jsonl}" \
  --out-dir "${OUT:-experiments/jev9b-${DESIGN:-choice8}-${SLURM_JOB_ID}}" --max-rows "${MAX_ROWS:-5000}" \
  --design "${DESIGN:-choice8}" --device cuda
