"""slurm/submit_h.sh is run against a stub sbatch in a scratch directory: no cluster needed."""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "slurm" / "submit_h.sh"
STUB = '#!/bin/bash\necho "$@" >> "$SBATCH_LOG"\nwc -l < "$SBATCH_LOG"\n'


@pytest.fixture
def project(tmp_path):
    """A repo-like directory with every input present, and a stub sbatch first on PATH."""
    (tmp_path / "data/items").mkdir(parents=True)
    (tmp_path / "data/xgen").mkdir(parents=True)
    (tmp_path / "data/items/mix7-choice8.pt").write_bytes(b"")
    (tmp_path / "data/xgen/mixed-val-g.jsonl").write_text("")
    (tmp_path / "horizon.jsonl").write_text("")
    (tmp_path / "llama.jsonl").write_text("")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stub = bin_dir / "sbatch"
    stub.write_text(STUB)
    stub.chmod(0o755)
    shutil.copy(SCRIPT, tmp_path / "submit_h.sh")  # run from a copy so slurm/ paths stay inert
    (tmp_path / "slurm").mkdir()
    return tmp_path


def _run(project, args, **env):
    full_env = {**os.environ, "PATH": f"{project / 'bin'}:{os.environ['PATH']}",
                "SBATCH_LOG": str(project / "sbatch.log"), "BASE_REVISION": "abc123",
                "TESTS": "llama:llama.jsonl", **env}
    return subprocess.run(["bash", "submit_h.sh", *args], cwd=project, env=full_env,
                          capture_output=True, text=True)


def _submitted(project):
    log = project / "sbatch.log"
    return log.read_text().splitlines() if log.exists() else []


def test_default_run_submits_choice8_only_on_the_green_validation_file(project):
    result = _run(project, ["run", "mix7", "horizon.jsonl", "1"])
    assert result.returncode == 0, result.stderr
    calls = _submitted(project)
    assert len(calls) == 7  # preprocess, merge, train, then per gate (argmax, threshold): validation + llama test
    assert not any("noul7" in c for c in calls)
    assert any("EVAL=data/xgen/mixed-val-g.jsonl" in c for c in calls)
    assert any("GATE=argmax" in c for c in calls) and any("GATE=threshold" in c for c in calls)


def test_scoring_uses_the_export_window_and_training_is_left_alone(project):
    result = _run(project, ["run", "mix7", "horizon.jsonl", "1"])
    assert result.returncode == 0, result.stderr
    calls = _submitted(project)
    scoring = [c for c in calls if c.endswith("slurm/evaluate.sbatch")]
    assert len(scoring) == 4 and all("MAX_LEN=512" in c for c in scoring)
    assert not any("MAX_LEN=" in c for c in calls if c not in scoring)


def test_missing_input_fails_before_anything_is_submitted(project):
    (project / "data/items/mix7-choice8.pt").unlink()
    result = _run(project, ["run", "mix7", "horizon.jsonl", "1"])
    assert result.returncode == 1
    assert "data/items/mix7-choice8.pt" in result.stderr
    assert _submitted(project) == []


def test_missing_test_set_fails_before_anything_is_submitted(project):
    result = _run(project, ["run", "mix7", "horizon.jsonl", "1"], TESTS="llama:nope.jsonl")
    assert result.returncode == 1 and "nope.jsonl" in result.stderr
    assert _submitted(project) == []


def test_test_sets_must_be_named_pairs(project):
    result = _run(project, ["run", "mix7", "horizon.jsonl", "1"], TESTS="llama.jsonl")
    assert result.returncode == 2
    assert _submitted(project) == []


def test_a_rejected_submission_is_retried(project):
    flaky = 'if [ ! -e "$SBATCH_LOG.failed" ]; then touch "$SBATCH_LOG.failed"; exit 1; fi\n'
    (project / "bin/sbatch").write_text(STUB.replace("\n", "\n" + flaky, 1))
    result = _run(project, ["run", "mix7", "horizon.jsonl", "1"])
    assert result.returncode == 0, result.stderr
    assert len(_submitted(project)) == 7
