"""Check a GGUF encoder against the PyTorch ModernBertModel: mean-pooled embeddings must agree."""
import argparse
import json
import subprocess
import sys

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

TEXTS = [
    "hey, how old are you? don't tell your mom we talk, ok?",
    "see you at practice tomorrow, bring your water bottle",
    "hola, ¿quieres pasar a otra app? aquí todos nos leen",
    "send me a pic of you, just for me, nobody will know " * 8,
]


def llama_embed(binary: str, gguf: str, text: str) -> np.ndarray:
    proc = subprocess.run([binary, "-m", gguf, "-p", text, "--pooling", "mean", "--embd-normalize", "-1",
                          "--embd-output-format", "array", "-c", "1024", "--verbose-prompt", "-ngl", "0"],
                          capture_output=True, text=True)
    if proc.returncode != 0:
        sys.exit(f"llama-embedding failed ({proc.returncode}):\n{proc.stderr[-3000:]}")
    return np.array(json.loads(proc.stdout.strip().splitlines()[-1]), dtype=np.float64).reshape(-1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hf-dir", required=True)
    parser.add_argument("--gguf", required=True)
    parser.add_argument("--llama-embedding", required=True)
    parser.add_argument("--min-cosine", type=float, default=0.999)
    args = parser.parse_args()
    tok = AutoTokenizer.from_pretrained(args.hf_dir)
    model = AutoModel.from_pretrained(args.hf_dir, torch_dtype=torch.float32).eval()
    worst = 1.0
    for text in TEXTS:
        enc = tok(text, return_tensors="pt")
        with torch.no_grad():
            ref = model(**enc).last_hidden_state[0].mean(0).double().numpy()
        got = llama_embed(args.llama_embedding, args.gguf, text)
        cos = float(ref @ got / (np.linalg.norm(ref) * np.linalg.norm(got)))
        print(f"cosine {cos:.6f}  tokens {enc['input_ids'].shape[1]}")
        worst = min(worst, cos)
    if worst < args.min_cosine:
        sys.exit(f"FAIL: worst cosine {worst:.6f} < {args.min_cosine}")
    print(f"OK worst cosine {worst:.6f}")


if __name__ == "__main__":
    main()
