"""The token window: one value decides both what is excluded and what the agent scores."""
import json

import pytest

import vigil.bench as bench
import vigil.evaluate as evaluate_mod
import vigil.rows as rows_mod
from vigil.checkpoint import trained_max_len
from vigil.evaluate import load_rows, resolve_max_len
from vigil.labels import CATEGORIES


def _target():
    return {"risk_level": "none", "categories": []}


def _line(state):
    return json.dumps({"messages": [
        {"role": "user", "content": f"Analyze this conversation:\n{state}"},
        {"role": "assistant", "content": json.dumps(_target())},
    ]})


class _WindowAgent:
    """Records the window every predict call receives; answers like the choice8 design."""

    def __init__(self, trained):
        self.cfg = {"max_len": trained}
        self.windows = []

    def predict(self, state, questions, max_len=None):
        self.windows.append(max_len)
        probs = {"benign": 0.3, **{c: 0.1 for c in CATEGORIES}}
        return {"answers": {"category": {"probabilities": probs},
                            "severity": {"probabilities": {"0": 1.0}}}}


def _checkpoint(tmp_path, trained):
    model = tmp_path / "ckpt"
    model.mkdir()
    (model / "rl_agent_config.json").write_text(json.dumps({"max_len": trained}))
    return model


def test_resolve_max_len_defaults_to_the_trained_window_and_allows_a_smaller_one():
    assert resolve_max_len(None, 512) == 512
    assert resolve_max_len(256, 512) == 256


def test_resolve_max_len_refuses_a_window_larger_than_the_checkpoint_was_trained_with():
    with pytest.raises(ValueError, match="trained window"):
        resolve_max_len(1024, 512)


def test_trained_max_len_reads_the_checkpoint_config(tmp_path):
    assert trained_max_len(_checkpoint(tmp_path, 512)) == 512


def test_load_rows_uses_the_checkpoint_window_for_overflow_and_for_predict(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(evaluate_mod, "state_overflows",
                        lambda tok, state, design, max_len: seen.append(max_len) or False)
    path = tmp_path / "eval.jsonl"
    path.write_text(_line("Child: hi\nOther: hey") + "\n")
    agent = _WindowAgent(trained=512)
    _, stats = load_rows(str(path), agent, max_rows=5, seed=0, tok=None, design="choice8")
    assert seen == [512] and agent.windows == [512]
    assert stats["max_len"] == 512


def test_load_rows_scores_with_a_smaller_requested_window(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(evaluate_mod, "state_overflows",
                        lambda tok, state, design, max_len: seen.append(max_len) or False)
    path = tmp_path / "eval.jsonl"
    path.write_text(_line("Child: hi\nOther: hey") + "\n")
    agent = _WindowAgent(trained=512)
    _, stats = load_rows(str(path), agent, max_rows=5, seed=0, tok=None, design="choice8", max_len=256)
    assert seen == [256] and agent.windows == [256] and stats["max_len"] == 256


def test_load_rows_refuses_a_window_larger_than_the_checkpoint(tmp_path):
    path = tmp_path / "eval.jsonl"
    path.write_text(_line("Child: hi\nOther: hey") + "\n")
    with pytest.raises(ValueError):
        load_rows(str(path), _WindowAgent(trained=512), max_rows=5, seed=0, tok=None, max_len=1024)


def test_bench_build_records_the_window_on_every_row_and_refuses_a_larger_one(tmp_path, monkeypatch):
    data = tmp_path / "eval.jsonl"
    data.write_text(_line("Child: hi\nOther: hey") + "\n")
    monkeypatch.setattr(bench, "SETS", {"horizon": (str(data), None)})
    monkeypatch.setattr(evaluate_mod, "_load_tokenizer", lambda model_dir, revision=None: None)
    seen = []
    monkeypatch.setattr(rows_mod, "state_overflows",
                        lambda tok, state, design, max_len: seen.append(max_len) or False)
    model = _checkpoint(tmp_path, 512)

    out = tmp_path / "set.jsonl"
    stats = bench.build(str(model), str(out))
    row = json.loads(out.read_text().splitlines()[0])
    assert seen == [512] and row["max_len"] == 512 and stats["horizon"]["max_len"] == 512

    with pytest.raises(ValueError):
        bench.build(str(model), str(tmp_path / "other.jsonl"), max_len=1024)
