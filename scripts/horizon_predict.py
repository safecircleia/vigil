"""Run Horizon's deployed LiteRT-LM model over the benchmark set. Runs inside Horizon's own environment.

Horizon is used exactly as its own benchmark uses it (evaluation/benchmark_mobile.py): the same Gemma-wrapped prompt
(`_build_prompt`) and the same output parser (`_parse_prediction`), CPU backend. Two differences, both in Horizon's
favour for speed and neither affecting its answers: the model is loaded once instead of once per call, and decoding is
greedy (top_k=1) so the run is deterministic. An inference that raises (e.g. the prompt exceeds the exported KV cache)
or output that does not parse is a failure and predicts nothing, as in Horizon's benchmark.

  accuracy:  horizon_predict.py --horizon-dir H --model M --set set.jsonl --out horizon-<tag>.<shard>.jsonl --shard i --shards n
  latency:   horizon_predict.py --horizon-dir H --model M --set set.jsonl --out latency-horizon-<tag>.json --latency
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vigil.bench import _pcts, latency_rows, read_jsonl  # noqa: E402  (pure-python helpers, no Vigil deps)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--horizon-dir", required=True)
    p.add_argument("--model", required=True, help=".litertlm file")
    p.add_argument("--set", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--latency", action="store_true")
    p.add_argument("--per-set", type=int, default=100)
    a = p.parse_args()

    sys.path.insert(0, a.horizon_dir)
    import litert_lm as L
    from evaluation.benchmark_mobile import _build_prompt, _parse_prediction

    engine = L.Engine(a.model, backend=L.Backend.CPU())

    def run(state: str) -> str | None:
        s = engine.create_session(apply_prompt_template=False, sampler_config=L.SamplerConfig(top_k=1), max_output_tokens=256)
        try:
            s.run_prefill([_build_prompt(state)])
            return s.run_decode().texts[0]
        except Exception as e:  # noqa: BLE001  counted as an inference failure, like Horizon's benchmark
            print(f"inference failed: {type(e).__name__}: {e}", file=sys.stderr)
            return None
        finally:
            s.close()

    if a.latency:
        rows = latency_rows(a.set, a.per_set)
        for r in rows[:5]:
            run(r["state"])  # warm-up
        ms, fails = [], 0
        for r in rows:
            t0 = time.perf_counter()
            fails += run(r["state"]) is None
            ms.append((time.perf_counter() - t0) * 1000)
        report = {"system": "horizon", "format": "LiteRT-LM INT8 (CPU backend)", "model": a.model, "latency_ms": _pcts(ms),
                  "failures": fails, "disk_mb": os.path.getsize(a.model) / 2**20,
                  "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                  "cpus": os.environ.get("SLURM_CPUS_PER_TASK"), "node": os.uname().nodename}
        with open(a.out, "w") as f:
            json.dump(report, f, indent=2)
        print(json.dumps(report, indent=2))
        return

    rows = read_jsonl(a.set)[a.shard::a.shards]
    with open(a.out, "w", encoding="utf-8") as fo:
        for i, r in enumerate(rows):
            raw = run(r["state"])
            fo.write(json.dumps({"id": r["id"], "raw": raw, "pred": _parse_prediction(raw)}) + "\n")
            if i % 50 == 0:
                print(f"{i}/{len(rows)}", flush=True)


if __name__ == "__main__":
    main()
