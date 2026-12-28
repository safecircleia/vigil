from vigil.bench import horizon_probs, score_system

ROWS = [
    {"id": "a", "gold_categories": ["grooming"], "gold_severity": 3},
    {"id": "b", "gold_categories": ["bullying"], "gold_severity": 2},
    {"id": "c", "gold_categories": [], "gold_severity": 0},
    {"id": "d", "gold_categories": [], "gold_severity": 0},
]


def test_horizon_categories_become_hard_scores():
    p = horizon_probs({"risk_level": "high", "categories": ["grooming"]})
    assert p["grooming"] == 1.0 and p["bullying"] == 0.0 and p["_flag"] == 0.0


def test_horizon_risk_without_category_is_a_flag_but_never_a_correct_catch():
    preds = {"a": horizon_probs({"risk_level": "high", "categories": []}),  # flagged, wrong category
             "b": horizon_probs({"risk_level": "low", "categories": ["bullying"]}),
             "c": horizon_probs({"risk_level": "medium", "categories": ["benign"]}),  # false alarm via risk level
             "d": horizon_probs(None)}  # failure predicts nothing
    s = score_system(ROWS, preds, {})
    assert s["catch_correct_counts"] == [1, 2]
    assert s["catch_any"] == 1.0
    assert s["benign_false_alarms_counts"] == [1, 2]


def test_vigil_scores_use_the_given_thresholds():
    zero = {c: 0.0 for c in ("grooming", "bullying", "sexual_content", "isolation", "personal_info", "platform_migration", "threats")}
    preds = {"a": {**zero, "grooming": 0.03}, "b": {**zero, "bullying": 0.01}, "c": {**zero, "threats": 0.2}, "d": zero}
    s = score_system(ROWS, preds, {**{c: 0.5 for c in zero}, "grooming": 0.02, "bullying": 0.02})
    assert s["catch_correct_counts"] == [1, 2]
    assert s["benign_false_alarms_counts"] == [0, 2]
