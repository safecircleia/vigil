"""Vigil vs Horizon benchmark: one row set, both systems, one metric definition.

  build   -> set.jsonl                 the rows both systems score (Horizon eval subsample + the two unseen sets)
  vigil   -> vigil-<tag>.jsonl         Vigil category probabilities per row (thresholds from a validation report)
  latency -> latency-vigil.json        per-conversation CPU time of the ONNX export, model loaded once
  score   -> report.json, report.md    both systems through vigil.metrics, same definitions

Horizon's predictions come from scripts/horizon_predict.py, run inside Horizon's own environment with its own
prompt and parser; nothing from Horizon is imported here.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import resource
import statistics
import time

from vigil.gate import gated_row
from vigil.labels import CATEGORIES, parse_target

SEED = 20260922
SETS = {  # name -> (jsonl, rows to keep; None = all)
    "horizon": ("data/source/eval.jsonl", 2000),
    "llama": ("data/xgen/xgen-llama31-8b.jsonl", None),
    "qwen3": ("data/xgen/xgen-qwen3-test.jsonl", None),
}


def _pick(n_lines: int, keep: int | None) -> list:
    from vigil.evaluate import sample_indices

    if keep is None:
        return list(range(n_lines))
    # A subset of the exact 5,000-row sample the published Vigil results used.
    five_k = sample_indices(n_lines, 5000, SEED)
    return sorted(random.Random(SEED).sample(five_k, min(keep, len(five_k))))


def build(model_dir: str, out: str, design: str = "choice8", max_len: int | None = None) -> dict:
    from vigil.checkpoint import trained_max_len
    from vigil.evaluate import _load_tokenizer, resolve_max_len
    from vigil.rows import split_messages, state_overflows

    window = resolve_max_len(max_len, trained_max_len(model_dir))
    tok = _load_tokenizer(model_dir)
    stats = {}
    with open(out, "w", encoding="utf-8") as fo:
        for name, (path, keep) in SETS.items():
            with open(path, encoding="utf-8") as f:
                lines = [line for line in f if line.strip()]
            kept = overflow = 0
            for i in _pick(len(lines), keep):
                state, raw = split_messages(json.loads(lines[i])["messages"])
                if state_overflows(tok, state, design, window):  # Vigil cannot read it whole; excluded for both systems
                    overflow += 1
                    continue
                lab = parse_target(raw)
                fo.write(json.dumps({"id": f"{name}-{i}", "set": name, "state": state, "max_len": window,
                                     "gold_categories": sorted(lab.categories), "gold_severity": lab.severity}) + "\n")
                kept += 1
            stats[name] = {"rows": kept, "overflow_excluded": overflow, "max_len": window}
    return stats


def read_jsonl(path: str) -> list:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def predict_vigil(model_dir: str, set_path: str, out: str, device: str, design: str = "choice8") -> None:
    import laya

    from vigil.evaluate import _benign_prob, _category_probs, resolve_max_len
    from vigil.questions import build_questions

    agent = laya.Agent(model_dir, device=device)
    q = build_questions(design)
    with open(out, "w", encoding="utf-8") as fo:
        for r in read_jsonl(set_path):
            # Each row is scored with the window the set was built with; a larger one is refused.
            window = resolve_max_len(r["max_len"], agent.cfg["max_len"])
            answers = agent.predict(r["state"], q, max_len=window)["answers"]
            probs = _category_probs(answers, design)
            fo.write(json.dumps({"id": r["id"], "probs": probs, "benign": _benign_prob(answers, design)}) + "\n")


def _pcts(ms: list) -> dict:
    s = sorted(ms)
    return {"p50": statistics.median(s), "p95": s[int(0.95 * (len(s) - 1))], "mean": statistics.fmean(s), "n": len(s)}


def latency_rows(set_path: str, per_set: int) -> list:
    rows = read_jsonl(set_path)
    rng = random.Random(SEED)
    out = []
    for name in SETS:
        group = [r for r in rows if r["set"] == name]
        out += rng.sample(group, min(per_set, len(group)))
    return out


def latency_vigil(model_dir: str, onnx_path: str, set_path: str, out: str, per_set: int, design: str = "choice8") -> dict:
    from laya.onnx_agent import ONNXAgent

    from vigil.questions import build_questions

    rows = latency_rows(set_path, per_set)
    q = build_questions(design)
    agent = ONNXAgent(model_dir, onnx_path=onnx_path)
    for r in rows[:5]:
        agent.predict(r["state"], q)  # warm-up
    ms = []
    for r in rows:
        t0 = time.perf_counter()
        agent.predict(r["state"], q)
        ms.append((time.perf_counter() - t0) * 1000)
    disk = sum(os.path.getsize(p) for p in glob.glob(onnx_path + "*"))
    report = {"system": "vigil", "format": "ONNX fp32 (ONNX Runtime, CPU)", "latency_ms": _pcts(ms),
              "disk_mb": disk / 2**20, "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
              "cpus": os.environ.get("SLURM_CPUS_PER_TASK"), "node": os.uname().nodename}
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    return report


# ── scoring ──

def horizon_probs(pred: dict | None) -> dict:
    """Horizon answers with categories, not scores: a predicted category counts as probability 1.

    A risk level other than none with no usable category still counts as a flag (Horizon's own binary rule);
    it is recorded under the '_flag' key so it raises a false alarm but never matches a gold category."""
    pred = pred or {}
    cats = pred.get("categories") or []
    if isinstance(cats, str):
        cats = [cats]
    probs = {c: 1.0 if c in cats else 0.0 for c in CATEGORIES}
    probs["_flag"] = 1.0 if (pred.get("risk_level", "none") != "none" and not any(probs.values())) else 0.0
    return probs


def score_system(rows: list, preds: dict, thresholds: dict) -> dict:
    from vigil.metrics import (benign_false_alarms, catch_rate, category_catch_rate, per_category_recall,
                               precision, wilson_interval)

    scored = [{"gold_categories": frozenset(r["gold_categories"]), "gold_severity": r["gold_severity"],
               "probs": preds[r["id"]]} for r in rows if r["id"] in preds]
    cc, cc_n = category_catch_rate(scored, thresholds)
    fa, fa_n = benign_false_alarms(scored, thresholds)
    any_c, any_n = catch_rate(scored, thresholds)
    rec = per_category_recall(scored, thresholds)
    return {
        "rows": len(scored),
        "catch_correct": cc / cc_n if cc_n else None, "catch_correct_counts": [cc, cc_n],
        "catch_correct_ci95": wilson_interval(cc, cc_n) if cc_n else None,
        "benign_false_alarms": fa / fa_n if fa_n else None, "benign_false_alarms_counts": [fa, fa_n],
        "benign_false_alarms_ci95": wilson_interval(fa, fa_n) if fa_n else None,
        "catch_any": any_c / any_n if any_n else None,
        "per_category_recall": {c: (h / n if n else None) for c, (h, n) in rec.items()},
        "per_category_precision": {c: (tp / fl if fl else None) for c, (tp, fl) in
                                   ((c, precision(scored, thresholds, c)) for c in CATEGORIES)},
    }


def score(bench_dir: str, vigil_tags: list, vigil_thresholds: list, horizon_tags: list) -> dict:
    rows = read_jsonl(os.path.join(bench_dir, "set.jsonl"))
    report = {"sets": {}, "latency": {}}
    for name in SETS:
        sub = [r for r in rows if r["set"] == name]
        entry: dict = {"rows": len(sub), "benign": sum(r["gold_severity"] == 0 for r in sub)}
        seeds = []
        for tag, thr_path in zip(vigil_tags, vigil_thresholds):
            with open(thr_path) as f:
                report_thr = json.load(f)
            thr, gate = report_thr["thresholds"], report_thr.get("gate", "threshold")
            preds = {p["id"]: gated_row(p, gate)["probs"]
                     for p in read_jsonl(os.path.join(bench_dir, f"vigil-{tag}.jsonl"))}
            seeds.append(score_system(sub, preds, thr))
        entry["vigil_seeds"] = seeds
        entry["vigil"] = {k: statistics.fmean(s[k] for s in seeds) for k in ("catch_correct", "benign_false_alarms", "catch_any")}
        for tag in horizon_tags:
            preds = read_jsonl(os.path.join(bench_dir, f"horizon-{tag}.jsonl"))
            by_id = {p["id"]: horizon_probs(p["pred"]) for p in preds}
            entry[f"horizon-{tag}"] = {**score_system(sub, by_id, {}),
                                       "failures": sum(p["pred"] is None for p in preds if p["id"].startswith(name + "-"))}
        report["sets"][name] = entry
    for path in sorted(glob.glob(os.path.join(bench_dir, "latency-*.json"))):
        with open(path) as f:
            report["latency"][os.path.basename(path)[8:-5]] = json.load(f)
    with open(os.path.join(bench_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=2)
    with open(os.path.join(bench_dir, "report.md"), "w") as f:
        f.write(render(report))
    return report


def render(report: dict) -> str:
    pct = lambda v: "n/a" if v is None else f"{v:.1%}"  # noqa: E731
    lines = ["# Vigil vs Horizon benchmark", "", "| Set | System | Rows | Catch (correct category) | Benign false alarms |",
             "|---|---|---|---|---|"]
    for name, e in report["sets"].items():
        lines.append(f"| {name} | vigil (mean of {len(e['vigil_seeds'])} seeds) | {e['rows']} | "
                     f"{pct(e['vigil']['catch_correct'])} | {pct(e['vigil']['benign_false_alarms'])} |")
        for k, v in e.items():
            if k.startswith("horizon-"):
                lines.append(f"| {name} | {k} | {v['rows']} | {pct(v['catch_correct'])} | {pct(v['benign_false_alarms'])} |")
    lines += ["", "| System | Format | Latency p50 / p95 (ms) | Disk (MiB) | Peak RSS (MiB) | Node |", "|---|---|---|---|---|---|"]
    for k, v in report["latency"].items():
        lines.append(f"| {k} | {v['format']} | {v['latency_ms']['p50']:.0f} / {v['latency_ms']['p95']:.0f} | "
                     f"{v['disk_mb']:.0f} | {v['peak_rss_mb']:.0f} | {v['node']} ({v['cpus']} CPUs) |")
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--model-dir", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--max-len", type=int, default=None,
                   help="window in tokens; default: the checkpoint's trained window")
    v = sub.add_parser("vigil")
    v.add_argument("--model-dir", required=True)
    v.add_argument("--set", required=True)
    v.add_argument("--out", required=True)
    v.add_argument("--device", default="cuda")
    lt = sub.add_parser("latency")
    lt.add_argument("--model-dir", required=True)
    lt.add_argument("--onnx", required=True)
    lt.add_argument("--set", required=True)
    lt.add_argument("--out", required=True)
    lt.add_argument("--per-set", type=int, default=100)
    s = sub.add_parser("score")
    s.add_argument("--dir", required=True)
    s.add_argument("--vigil", nargs="+", required=True, help="tags of vigil-<tag>.jsonl files")
    s.add_argument("--thresholds", nargs="+", required=True, help="one report.json per Vigil tag")
    s.add_argument("--horizon", nargs="*", default=[], help="tags of horizon-<tag>.jsonl files")
    a = p.parse_args()
    if a.cmd == "build":
        print(json.dumps(build(a.model_dir, a.out, max_len=a.max_len), indent=2))
    elif a.cmd == "vigil":
        predict_vigil(a.model_dir, a.set, a.out, a.device)
    elif a.cmd == "latency":
        print(json.dumps(latency_vigil(a.model_dir, a.onnx, a.set, a.out, a.per_set), indent=2))
    else:
        print(render(score(a.dir, a.vigil, a.thresholds, a.horizon)))


if __name__ == "__main__":
    main()
