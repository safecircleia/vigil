"""Broader GGUF check: PyTorch Agent vs llama-laya-cli over eval conversations, compared at the shipped thresholds."""
import argparse
import json
import sys

import numpy as np

from scripts.verify_laya_gguf import run_cli
from vigil.evaluate import _category_probs
from vigil.labels import CATEGORIES
from vigil.questions import build_questions
from vigil.rows import split_messages


def main() -> None:
    import laya

    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--cli", required=True)
    p.add_argument("--gguf", required=True)
    p.add_argument("--spec", required=True)
    p.add_argument("--eval", required=True)
    p.add_argument("--n", type=int, default=150)
    p.add_argument("--max-chars", type=int, default=1500)
    p.add_argument("--threads", type=int, default=8)
    args = p.parse_args()
    agent = laya.Agent(args.checkpoint, device="cpu")
    questions = build_questions("choice8")
    thresholds = np.array([json.load(open(args.spec))["thresholds"][c] for c in CATEGORIES])
    states = []
    with open(args.eval, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                state = split_messages(json.loads(line)["messages"])[0]
                if len(state) <= args.max_chars:  # keep well inside the 1024-token window
                    states.append(state)
            if len(states) == args.n:
                break
    worst, flips = 0.0, 0
    for state in states:
        ref = _category_probs(agent.predict(state, questions)["answers"], "choice8")
        got = _category_probs(run_cli(args.cli, args.gguf, state, args.threads), "choice8")
        r, g = np.array([ref[c] for c in CATEGORIES]), np.array([got[c] for c in CATEGORIES])
        worst = max(worst, float(np.abs(r - g).max()))
        flips += int(((r >= thresholds) != (g >= thresholds)).sum())
    print(f"rows={len(states)} max|dp|={worst:.4f} flips={flips}/{len(states) * len(CATEGORIES)}")
    sys.exit(0)


if __name__ == "__main__":
    main()
