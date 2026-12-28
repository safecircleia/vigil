import pytest

from vigil.gate import MASKED, default_gate, gate_scores, gated_row, top1_category
from vigil.labels import CATEGORIES
from vigil.metrics import flagged, pick_threshold, pick_thresholds_greedy, top1_accuracy


def _probs(**overrides):
    base = {c: 0.02 for c in CATEGORIES}
    base.update(overrides)
    return base


def test_threshold_gate_passes_probabilities_through():
    probs = [0.1, 0.6, 0.0, 0.0, 0.0, 0.0, 0.2]
    assert gate_scores(probs, 0.9, "threshold") == probs


def test_argmax_gate_keeps_only_the_top_category():
    probs = [0.1, 0.6, 0.0, 0.0, 0.0, 0.0, 0.2]
    assert gate_scores(probs, 0.1, "argmax") == [MASKED, 0.6, MASKED, MASKED, MASKED, MASKED, MASKED]


def test_argmax_gate_masks_everything_when_benign_is_most_probable():
    probs = [0.1, 0.3, 0.0, 0.0, 0.0, 0.0, 0.2]
    assert gate_scores(probs, 0.5, "argmax") == [MASKED] * 7


def test_argmax_gate_gives_ties_to_benign_and_to_the_earlier_category():
    assert gate_scores([0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 0.3, "argmax") == [MASKED] * 7
    tied = gate_scores([0.4, 0.4, 0.0, 0.0, 0.0, 0.0, 0.0], 0.1, "argmax")
    assert tied[0] == 0.4 and tied[1] == MASKED


def test_argmax_gate_needs_the_benign_probability():
    with pytest.raises(ValueError, match="benign"):
        gate_scores([0.5] * 7, None, "argmax")


def test_unknown_gate_is_refused():
    with pytest.raises(ValueError):
        gate_scores([0.5] * 7, 0.1, "vote")


def test_default_gate_is_argmax_only_when_every_row_has_benign():
    assert default_gate([{"benign": 0.1}, {"benign": 0.2}]) == "argmax"
    assert default_gate([{"benign": 0.1}, {"benign": None}]) == "threshold"
    assert default_gate([]) == "threshold"


def test_masked_scores_are_never_flagged_at_any_threshold():
    row = gated_row({"probs": _probs(grooming=0.9, bullying=0.5), "benign": 0.01}, "argmax")
    assert flagged(row["probs"], {c: 0.0 for c in CATEGORIES}) == frozenset({"grooming"})


def test_top1_category_counts_benign_as_its_own_answer():
    assert top1_category({"probs": _probs(threats=0.7), "benign": 0.1}) == "threats"
    assert top1_category({"probs": _probs(threats=0.7), "benign": 0.9}) == "benign"
    assert top1_category({"probs": _probs(threats=0.7), "benign": None}) == "threats"


def test_top1_accuracy_only_scores_risky_rows():
    rows = [
        {"probs": _probs(grooming=0.8), "benign": 0.1, "gold_categories": frozenset({"grooming"})},
        {"probs": _probs(bullying=0.8), "benign": 0.1, "gold_categories": frozenset({"grooming"})},
        {"probs": _probs(), "benign": 0.9, "gold_categories": frozenset()},
    ]
    assert top1_accuracy(rows) == (1, 2)


def test_pick_threshold_ignores_masked_scores():
    scores = [MASKED, MASKED, 0.7, 0.9]
    golds = [True, True, True, False]
    thr, met = pick_threshold(scores, golds, 0.5)
    assert met and thr >= 0


def test_greedy_thresholds_stay_non_negative_under_the_argmax_gate():
    rows = []
    for i in range(40):
        risky = i % 2 == 0
        probs = _probs(grooming=0.9 if risky else 0.2, bullying=0.1)
        rows.append(gated_row({"probs": probs, "benign": 0.05 if risky else 0.8,
                               "gold_categories": frozenset({"grooming"} if risky else ()),
                               "gold_severity": 3 if risky else 0}, "argmax"))
    found = pick_thresholds_greedy(rows, 0.1)
    assert all(t >= 0 for t in found["thresholds"].values())
    assert found["met"]


def test_on_device_flags_follow_the_gate_in_the_spec():
    import numpy as np

    from vigil.ondevice import flagged_categories
    from vigil.labels import CATEGORIES as CATS

    spec = {"questions": {"category": {"marker_pos": list(range(8)), "temperature": 1.0},
                          "severity": {"marker_pos": list(range(5)), "temperature": 1.0}},
            "thresholds": {c: 0.5 for c in CATS}, "gate": "argmax"}
    logits = np.zeros((2, 8))
    logits[0][1] = 6.0  # option 1 is grooming (option 0 is benign)
    assert flagged_categories(logits, spec) == ["grooming"]
    logits[0][0] = 7.0  # benign now wins the choice, so nothing is flagged under the gate
    assert flagged_categories(logits, spec) == []
    # grooming is about 0.27 here: under the original rule a 0.2 threshold still flags it, the gate does not
    low = {**spec, "thresholds": {**spec["thresholds"], "grooming": 0.2}}
    assert flagged_categories(logits, {**low, "gate": "threshold"}) == ["grooming"]
    assert flagged_categories(logits, low) == []
    assert flagged_categories(logits, {k: v for k, v in low.items() if k != "gate"}) == ["grooming"]
