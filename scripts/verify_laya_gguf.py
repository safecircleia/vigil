"""Compare a Vigil GGUF run by llama.cpp's llama-laya-cli with the PyTorch reference probabilities.

Reference: litert/inference_golden.json (category probabilities + expected severity from PyTorch).
Decisions are compared at the shipped thresholds, the same bar the LiteRT export was held to.
"""
import argparse
import json
import subprocess
import sys
import tempfile

import numpy as np

from vigil.labels import CATEGORIES
from vigil.questions import build_questions


def run_cli(cli: str, gguf: str, text: str, threads: int) -> dict:
    payload = {"state": text, "questions": build_questions("choice8")}
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f:
        json.dump(payload, f)
    proc = subprocess.run([cli, "-m", gguf, "-f", f.name, "-t", str(threads)], capture_output=True, text=True)
    if proc.returncode != 0:
        sys.exit(f"llama-laya-cli failed ({proc.returncode}):\n{proc.stderr[-3000:]}")
    return json.loads(proc.stdout)["answers"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cli", required=True)
    p.add_argument("--gguf", required=True)
    p.add_argument("--golden", required=True)
    p.add_argument("--spec", required=True)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--max-prob-diff", type=float, default=0.02)
    args = p.parse_args()
    golden = json.load(open(args.golden, encoding="utf-8"))
    thresholds = np.array([json.load(open(args.spec))["thresholds"][c] for c in CATEGORIES])
    worst_p, worst_s, flips = 0.0, 0.0, 0
    for row in golden:
        ans = run_cli(args.cli, args.gguf, row["text"], args.threads)
        probs = ans["category"]["probabilities"]
        got = np.array([probs[c] for c in CATEGORIES])
        ref = np.array(row["category_probs"])
        worst_p = max(worst_p, float(np.abs(got - ref).max()))
        worst_s = max(worst_s, abs(ans["severity"]["score"] - row["severity_score"]))
        flips += int(((got >= thresholds) != (ref >= thresholds)).sum())
    print(f"rows={len(golden)} max|dp|={worst_p:.4f} max|dsev|={worst_s:.4f} flips={flips}/{len(golden) * len(CATEGORIES)}")
    if worst_p > args.max_prob_diff:
        sys.exit(f"FAIL: max prob diff {worst_p:.4f} > {args.max_prob_diff}")


if __name__ == "__main__":
    main()
