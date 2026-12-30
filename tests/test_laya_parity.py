import json

from vigil.parity import CHOICE_KEYS, SEVERITY_KEYS, compare, main


def _dump(path, cat_rows):
    rows = [{"category": c, "severity": [0.2] * 5} for c in cat_rows]
    path.write_text(json.dumps({"env": {"torch": "x", "laya": "y"}, "rows": rows}))
    return str(path)


def _probs(top, value=0.6):
    probs = [(1 - value) / (len(CHOICE_KEYS) - 1)] * len(CHOICE_KEYS)
    probs[CHOICE_KEYS.index(top)] = value
    return probs


def test_identical_dumps_pass(tmp_path):
    a = _dump(tmp_path / "a.json", [_probs("grooming")] * 3)
    b = _dump(tmp_path / "b.json", [_probs("grooming")] * 3)
    assert compare(a, b, tol=0.01) == 0


def test_small_numeric_drift_passes_within_tolerance(tmp_path):
    drifted = _probs("grooming")
    drifted[0] += 0.004
    drifted[1] -= 0.004
    a = _dump(tmp_path / "a.json", [_probs("grooming")])
    b = _dump(tmp_path / "b.json", [drifted])
    assert compare(a, b, tol=0.01) == 0


def test_top1_disagreement_fails_even_with_small_drift(tmp_path):
    a = _dump(tmp_path / "a.json", [_probs("grooming", 0.51), _probs("bullying", 0.5)])
    b = _dump(tmp_path / "b.json", [_probs("bullying", 0.51), _probs("bullying", 0.5)])
    assert compare(a, b, tol=0.5) == 1


def test_large_drift_fails(tmp_path):
    a = _dump(tmp_path / "a.json", [_probs("grooming", 0.6)])
    b = _dump(tmp_path / "b.json", [_probs("grooming", 0.4)])
    assert compare(a, b, tol=0.01) == 1


def test_row_count_mismatch_fails(tmp_path):
    a = _dump(tmp_path / "a.json", [_probs("grooming")])
    b = _dump(tmp_path / "b.json", [_probs("grooming")] * 2)
    assert compare(a, b, tol=0.01) == 1
    assert main(["compare", a, b]) == 1


def test_keys_cover_the_choice_and_severity_options():
    assert CHOICE_KEYS[0] == "benign" and len(CHOICE_KEYS) == 8
    assert len(SEVERITY_KEYS) == 5
