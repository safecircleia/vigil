"""Decision gates: how one conversation's category probabilities become flags.

"threshold" (the original rule): every category whose probability reaches its threshold is flagged.

"argmax" (benign-gated): the 8-way choice is decided first, benign or one of the seven categories, whichever
is most probable. A conversation is flagged only if that top category is not benign and its probability
reaches its threshold. Only the choice8 design has the benign probability, so only it can use this gate.

The gate turns a row into one score per category: the probability itself when the gate lets it through, and
MASKED (below every threshold) when it does not. Threshold fitting and scoring then work unchanged on those
scores. This module has no heavy imports, so the on-device reference can use it too.
"""
from __future__ import annotations

from collections.abc import Sequence

from vigil.labels import CATEGORIES

GATES = ("threshold", "argmax")
MASKED = -1.0  # thresholds are never negative, so a masked score is never flagged


def default_gate(rows: list) -> str:
    """The benign-gated rule when every row carries the benign probability, else the original rule."""
    return "argmax" if rows and all(r.get("benign") is not None for r in rows) else "threshold"


def gate_scores(cat_probs: Sequence[float], benign: float | None, gate: str) -> list:
    """Per-category scores (aligned with CATEGORIES) after the gate."""
    if gate not in GATES:
        raise ValueError(f"gate must be one of {GATES}, got {gate!r}")
    probs = [float(p) for p in cat_probs]
    if gate == "threshold":
        return probs
    if benign is None:
        raise ValueError("the argmax gate needs the benign probability (choice8 design)")
    top = max(range(len(probs)), key=probs.__getitem__)  # ties: the first category in CATEGORIES order
    if float(benign) >= probs[top]:
        return [MASKED] * len(probs)
    return [p if i == top else MASKED for i, p in enumerate(probs)]


def gated_row(row: dict, gate: str) -> dict:
    """A copy of a scored row whose `probs` are the gated scores (keys: CATEGORIES)."""
    scores = gate_scores([row["probs"][c] for c in CATEGORIES], row.get("benign"), gate)
    return {**row, "probs": dict(zip(CATEGORIES, scores))}


def top1_category(row: dict) -> str:
    """The category the gate's argmax picks: "benign" or one of the seven categories."""
    probs = row["probs"]
    top = max(CATEGORIES, key=probs.__getitem__)
    benign = row.get("benign")
    if benign is not None and float(benign) >= probs[top]:
        return "benign"
    return top
