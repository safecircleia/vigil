"""Offline test of seed ensembles and a cross-design cascade on saved per-row scores (no training, no GPU).

Thresholds are chosen ONLY on the validation file (first half, greedy rule, 2% benign false-alarm budget) and
applied unchanged to the held-out sets, same as the transfer tests in the results docs.

Usage: python scripts/offline_ensemble.py <experiments-dir> <group-prefix> <seed-suffix>...
  e.g. python scripts/offline_ensemble.py experiments c 1 2 3   (runs c1-choice8, c2-choice8, ... )
"""
from __future__ import annotations

import json
import os
import statistics
import sys

from vigil.labels import CATEGORIES
from vigil.metrics import (benign_false_alarms, category_catch_rate, flagged, pick_thresholds_greedy,
                           split_val_test)

BUDGET = 0.02
SEED = 20260922
SETS = {"horizon": "h", "llama": "llama", "qwen3": "qwen3"}


def load(exp: str, run: str, design: str, tag: str) -> list:
    path = os.path.join(exp, f"{run}-{design}-greedy-{tag}", "rows.json")
    with open(path) as f:
        rows = json.load(f)
    return [{**r, "gold_categories": frozenset(r["gold_categories"])} for r in rows]


def aligned(runs: list) -> bool:
    base = runs[0]
    return all(len(r) == len(base) and all(a["gold_categories"] == b["gold_categories"] and
                                           a["gold_severity"] == b["gold_severity"] for a, b in zip(base, r))
               for r in runs[1:])


def mean_rows(runs: list) -> list:
    out = []
    for i, base in enumerate(runs[0]):
        probs = {c: sum(r[i]["probs"][c] for r in runs) / len(runs) for c in CATEGORIES}
        out.append({"gold_categories": base["gold_categories"], "gold_severity": base["gold_severity"], "probs": probs})
    return out


def val_half(rows: list) -> list:
    idx, _ = split_val_test(len(rows), SEED)
    return [rows[i] for i in idx]


def thresholds_for(val_rows: list, budget: float = BUDGET) -> dict:
    return pick_thresholds_greedy(val_half(val_rows), budget)["thresholds"]


def score(rows: list, thr: dict) -> tuple:
    fa, nb = benign_false_alarms(rows, thr)
    hit, nr = category_catch_rate(rows, thr)
    return 100 * fa / nb, 100 * hit / nr


def score_and(rows_a: list, thr_a: dict, rows_b: list, thr_b: dict) -> tuple:
    both = [{"gold_categories": a["gold_categories"], "gold_severity": a["gold_severity"],
             "probs": {c: 1.0 if c in flagged(a["probs"], thr_a) and c in flagged(b["probs"], thr_b) else 0.0
                       for c in CATEGORIES}} for a, b in zip(rows_a, rows_b)]
    return score(both, {c: 0.5 for c in CATEGORIES})


def pick_and_budget(val_a: list, val_b: list) -> tuple:
    """Largest per-design budget whose AND-combination still meets the 2% budget on validation."""
    best = None
    for b in (0.02, 0.04, 0.06, 0.08, 0.10, 0.15, 0.20, 0.30):
        ta, tb = thresholds_for(val_a, b), thresholds_for(val_b, b)
        fa, recall = score_and(val_half(val_a), ta, val_half(val_b), tb)
        if fa <= 100 * BUDGET + 1e-9:
            best = (b, ta, tb, recall)
    return best


def fmt(vals: list) -> str:
    return f"{statistics.mean(vals):5.1f}±{statistics.pstdev(vals) if len(vals) > 1 else 0:3.1f}"


def main() -> None:
    exp, prefix, suffixes = sys.argv[1], sys.argv[2], sys.argv[3:]
    runs = [f"{prefix}{s}" for s in suffixes]
    data = {(d, t): [load(exp, r, d, t) for r in runs] for d in ("choice8", "noul7") for t in ("val", *SETS.values())}
    for key, rs in data.items():
        if not aligned(rs):
            print(f"WARNING: rows not aligned across seeds for {key}")
    for t in ("val", *SETS.values()):
        if len(data[("choice8", t)][0]) != len(data[("noul7", t)][0]) or not aligned([data[("choice8", t)][0], data[("noul7", t)][0]]):
            print(f"WARNING: choice8 and noul7 rows differ on {t}; cross-design numbers invalid")
    print(f"group {prefix}, seeds {suffixes}; cells are FA% / correct-category catch% (mean±sd over seeds where applicable)\n")
    header = f"{'config':34s}" + "".join(f"{n:>24s}" for n in SETS)
    print(header)

    def report(name: str, per_set: dict) -> None:
        cells = []
        for n in SETS:
            v = per_set[n]
            cells.append(f"{fmt([a for a, _ in v])} / {fmt([b for _, b in v])}")
        print(f"{name:34s}" + "".join(f"{c:>24s}" for c in cells))

    for design in ("choice8", "noul7"):
        single = {n: [] for n in SETS}
        for i in range(len(runs)):
            thr = thresholds_for(data[(design, "val")][i])
            for n, t in SETS.items():
                single[n].append(score(data[(design, t)][i], thr))
        report(f"{design} single seed", single)
        ens_val = mean_rows([data[(design, "val")][i] for i in range(len(runs))])
        thr = thresholds_for(ens_val)
        report(f"{design} seed-mean ({len(runs)})", {n: [score(mean_rows(data[(design, t)]), thr)] for n, t in SETS.items()})

    ens = {d: {t: mean_rows(data[(d, t)]) for t in ("val", *SETS.values())} for d in ("choice8", "noul7")}
    # cross-design average of the two seed-ensembles
    avg = {t: mean_rows([ens["choice8"][t], ens["noul7"][t]]) for t in ens["choice8"]}
    thr = thresholds_for(avg["val"])
    report("choice8+noul7 mean (seed-mean)", {n: [score(avg[t], thr)] for n, t in SETS.items()})
    # AND cascade of the two seed-ensembles
    found = pick_and_budget(ens["choice8"]["val"], ens["noul7"]["val"])
    if found:
        b, ta, tb, _ = found
        report(f"AND cascade (per-design FA {b:.0%})",
               {n: [score_and(ens["choice8"][t], ta, ens["noul7"][t], tb)] for n, t in SETS.items()})
    else:
        print("AND cascade: no budget met on validation")


if __name__ == "__main__":
    main()
