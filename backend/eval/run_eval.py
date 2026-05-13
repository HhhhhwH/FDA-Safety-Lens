"""Main eval runner.

Usage:
    cd backend
    ../.agent-env/bin/python -m eval.run_eval                   # full eval
    ../.agent-env/bin/python -m eval.run_eval --baselines our_agent  # subset
    ../.agent-env/bin/python -m eval.run_eval --cases diabetes-domain-zh,drug-cn-loratadine
    ../.agent-env/bin/python -m eval.run_eval --smoke           # one case to verify wiring

Outputs:
    backend/eval/reports/eval_<timestamp>.json   — full structured results
    backend/eval/reports/eval_<timestamp>.md     — human-readable comparison table
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from app.config import load_env
from eval.baselines import all_baselines, BaselineResult
from eval.metrics import score_run, aggregate, MetricScore


GOLDEN_PATH = Path(__file__).resolve().parent / "golden_runs.jsonl"
REPORTS_DIR = Path(__file__).resolve().parent / "reports"


def load_golden_cases(filter_ids: list[str] | None = None) -> list[dict[str, Any]]:
    cases = []
    for line in GOLDEN_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("//"):
            continue
        case = json.loads(line)
        if filter_ids and case["id"] not in filter_ids:
            continue
        cases.append(case)
    return cases


def run_one(baseline, case: dict[str, Any]) -> tuple[BaselineResult, dict[str, MetricScore]]:
    print(f"  ▶ {baseline.name:<14} on {case['id']:<28}", end=" ", flush=True)
    res = baseline.run(case)
    if res.error:
        print(f"ERR  {res.error[:80]}")
        return res, {}
    scores = score_run(res.result, case["expected"])
    avg = sum(s.value for s in scores.values()) / max(len(scores), 1)
    print(f"OK   avg={avg:.2f}  {res.elapsed_seconds:.1f}s")
    return res, scores


def write_markdown_report(out_path: Path, all_scores: dict[str, dict[str, dict[str, MetricScore]]],
                          all_results: dict[str, dict[str, BaselineResult]]) -> None:
    """Build the cross-baseline comparison table.

    Layout:
      table 1: per-metric average across all cases, one row per baseline
      table 2: per-case detail (pivot — case rows × baseline columns showing avg score)
      appendix: every case's per-metric breakdown for our_agent
    """
    metric_names = ["drug_recall", "drug_blocklist_clean", "signal_recall",
                    "section_completeness", "forbidden_phrase_clean", "fact_support",
                    "search_query_correct", "returned_records"]
    baseline_names = list(all_scores.keys())

    lines: list[str] = []
    lines.append(f"# FDA Safety Lens Eval Report\n")
    lines.append(f"_Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}_\n")

    # === Table 1: aggregate per baseline ===
    lines.append("## 1. Aggregate scores (averaged across all applicable cases)\n")
    header = ["Baseline"] + metric_names + ["Avg latency (s)"]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("| " + " | ".join(["---"] * len(header)) + " |")
    for bname in baseline_names:
        per_case = all_scores[bname]
        agg = aggregate(per_case)
        latency_avg = 0.0
        latency_count = 0
        for case_id, br in all_results.get(bname, {}).items():
            if not br.error:
                latency_avg += br.elapsed_seconds
                latency_count += 1
        latency_str = f"{latency_avg / latency_count:.1f}" if latency_count else "—"
        row = [f"**{bname}**"]
        for m in metric_names:
            v = agg.get(m)
            row.append(f"{v:.2f}" if v is not None else "—")
        row.append(latency_str)
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")

    # === Table 2: per-case averages ===
    lines.append("## 2. Per-case average score (each cell = mean of applicable metrics)\n")
    case_ids = sorted({cid for s in all_scores.values() for cid in s.keys()})
    header = ["Case"] + baseline_names
    lines.append("| " + " | ".join(header) + " |")
    lines.append("| " + " | ".join(["---"] * len(header)) + " |")
    for cid in case_ids:
        row = [cid]
        for bname in baseline_names:
            scores = all_scores[bname].get(cid, {})
            applicable = [s.value for s in scores.values()
                          if (s.raw or {}).get("applicable", True) is not False]
            if not applicable:
                row.append("—")
                continue
            avg = sum(applicable) / len(applicable)
            br = all_results.get(bname, {}).get(cid)
            mark = " ❌" if (br and br.error) else ""
            row.append(f"{avg:.2f}{mark}")
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")

    # === Appendix: detailed scores for our_agent ===
    lines.append("## 3. our_agent detailed metric scores per case\n")
    if "our_agent" in all_scores:
        for cid in case_ids:
            scores = all_scores["our_agent"].get(cid)
            if not scores:
                continue
            lines.append(f"\n### `{cid}`")
            br = all_results.get("our_agent", {}).get(cid)
            if br and br.error:
                lines.append(f"**ERROR**: {br.error}")
                continue
            for name, s in scores.items():
                lines.append(f"- **{name}**: {s.value:.2f} — {s.detail}")

    # === Errors section (if any) ===
    errors = []
    for bname, results in all_results.items():
        for cid, br in results.items():
            if br.error:
                errors.append((bname, cid, br.error))
    if errors:
        lines.append("\n## 4. Errors")
        for bname, cid, err in errors:
            lines.append(f"- `{bname}` × `{cid}`: {err}")

    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baselines", help="comma-separated subset (default: all)", default="")
    parser.add_argument("--cases", help="comma-separated case ids (default: all)", default="")
    parser.add_argument("--smoke", action="store_true", help="single-case sanity check")
    parser.add_argument("--out", help="report basename (default: eval_<ts>)", default="")
    args = parser.parse_args()

    load_env()

    baselines = all_baselines()
    if args.baselines:
        wanted = set(args.baselines.split(","))
        baselines = [b for b in baselines if b.name in wanted]
    if not baselines:
        print("No baselines selected.", file=sys.stderr)
        return 1

    case_filter = None
    if args.smoke:
        case_filter = ["drug-cn-loratadine"]  # representative single case
    elif args.cases:
        case_filter = args.cases.split(",")
    cases = load_golden_cases(case_filter)
    if not cases:
        print("No golden cases matched.", file=sys.stderr)
        return 1

    print(f"Eval scope: {len(cases)} cases × {len(baselines)} baselines = {len(cases) * len(baselines)} runs\n")

    all_results: dict[str, dict[str, BaselineResult]] = defaultdict(dict)
    all_scores: dict[str, dict[str, dict[str, MetricScore]]] = defaultdict(dict)

    for case in cases:
        print(f"\n=== case {case['id']} ({case.get('workflow', 'standard')}) ===")
        for baseline in baselines:
            res, scores = run_one(baseline, case)
            all_results[baseline.name][case["id"]] = res
            all_scores[baseline.name][case["id"]] = scores

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    basename = args.out or f"eval_{ts}"
    md_path = REPORTS_DIR / f"{basename}.md"
    json_path = REPORTS_DIR / f"{basename}.json"

    # Save raw structured results.
    serializable = {
        "results": {bname: {cid: {"elapsed_seconds": br.elapsed_seconds,
                                   "error": br.error,
                                   "result_keys": list(br.result.keys()) if br.result else [],
                                   "report_markdown_excerpt": (br.result.get("report_markdown") or "")[:1500]}
                            for cid, br in r.items()}
                    for bname, r in all_results.items()},
        "scores": {bname: {cid: {n: s.to_dict() for n, s in scores.items()}
                           for cid, scores in s.items()}
                   for bname, s in all_scores.items()},
    }
    json_path.write_text(json.dumps(serializable, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown_report(md_path, all_scores, all_results)

    print(f"\n✅ Eval complete:\n  json: {json_path}\n  md  : {md_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
