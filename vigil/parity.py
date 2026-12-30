"""Parity check for a laya or torch upgrade: the same conversations through two environments.

Run `dump` in the old and the new environment on the same checkpoint and inputs, then `compare`:

  <old-env>/bin/python -m vigil.parity dump --model DIR --eval JSONL --n 64 --out old.json
  <new-env>/bin/python -m vigil.parity dump --model DIR --eval JSONL --n 64 --out new.json
  python -m vigil.parity compare old.json new.json --tol 0.01

`compare` exits non-zero when any probability differs by more than --tol or when the two environments disagree
on the top-1 category (the argmax over benign and the seven categories). Probabilities are the Agent's own output,
after its temperature and rounding. `dump` runs the PyTorch Agent on CPU only, so it compares CPU inference
across environments; it does not compare GPU logits, and it does not run the .tflite graph the app ships.
"""
from __future__ import annotations

import argparse
import json
import random
import sys

from vigil.labels import CATEGORIES

CHOICE_KEYS = ("benign",) + CATEGORIES
SEVERITY_KEYS = tuple(str(k) for k in range(5))


def sample_states(jsonl_path: str, n: int, seed: int) -> list:
    from vigil.rows import split_messages

    with open(jsonl_path, encoding="utf-8") as f:
        lines = [line for line in f if line.strip()]
    picked = sorted(random.Random(seed).sample(range(len(lines)), min(n, len(lines))))
    return [split_messages(json.loads(lines[i])["messages"])[0] for i in picked]


def dump(model_dir: str, eval_jsonl: str, n: int, out: str, seed: int) -> None:
    import laya
    import torch

    from vigil.questions import build_questions

    agent = laya.Agent(model_dir, device="cpu")
    questions = build_questions("choice8")
    rows = []
    for state in sample_states(eval_jsonl, n, seed):
        answers = agent.predict(state, questions)["answers"]
        cat = answers["category"]["probabilities"]
        sev = answers["severity"]["probabilities"]
        rows.append({
            "category": [float(cat.get(k, 0.0)) for k in CHOICE_KEYS],
            "severity": [float(sev.get(k, 0.0)) for k in SEVERITY_KEYS],
        })
    env = {"torch": torch.__version__, "laya": getattr(laya, "__version__", "unknown")}
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"env": env, "rows": rows}, f)
    print(f"wrote {len(rows)} rows to {out} ({env})")


def compare(old_path: str, new_path: str, tol: float) -> int:
    with open(old_path, encoding="utf-8") as f:
        old = json.load(f)
    with open(new_path, encoding="utf-8") as f:
        new = json.load(f)
    if len(old["rows"]) != len(new["rows"]):
        print(f"row counts differ: {len(old['rows'])} vs {len(new['rows'])}")
        return 1
    max_cat = max_sev = 0.0
    top1_disagree = 0
    for a, b in zip(old["rows"], new["rows"]):
        max_cat = max(max_cat, max(abs(x - y) for x, y in zip(a["category"], b["category"])))
        max_sev = max(max_sev, max(abs(x - y) for x, y in zip(a["severity"], b["severity"])))
        top_a = max(range(len(CHOICE_KEYS)), key=a["category"].__getitem__)
        top_b = max(range(len(CHOICE_KEYS)), key=b["category"].__getitem__)
        top1_disagree += top_a != top_b
    print(f"old {old['env']} vs new {new['env']}")
    print(f"rows {len(old['rows'])}: max |dP| category {max_cat:.5f}, severity {max_sev:.5f}, "
          f"top-1 disagreements {top1_disagree}")
    ok = max(max_cat, max_sev) <= tol and top1_disagree == 0
    print("PARITY OK" if ok else f"PARITY FAILED (tolerance {tol})")
    return 0 if ok else 1


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dump", help="score sampled conversations and write probabilities to JSON")
    d.add_argument("--model", required=True, help="choice8 checkpoint dir")
    d.add_argument("--eval", required=True, help="messages JSONL")
    d.add_argument("--n", type=int, default=64)
    d.add_argument("--seed", type=int, default=7)
    d.add_argument("--out", required=True)
    c = sub.add_parser("compare", help="compare two dumps")
    c.add_argument("old")
    c.add_argument("new")
    c.add_argument("--tol", type=float, default=0.01)
    a = p.parse_args(argv)
    if a.cmd == "dump":
        dump(a.model, a.eval, a.n, a.out, a.seed)
        return 0
    return compare(a.old, a.new, a.tol)


if __name__ == "__main__":
    sys.exit(main())
