"""Run Google Cloud Gen AI Evaluation Service offline (BYOI) across benchmarks/csp-baseline.

Usage:
    .venv/bin/python scripts/run_gcp_offline_eval.py \
        --project csp-baseline-eval-2026 \
        --location us-central1 \
        --out out/gcp-offline-eval
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
import agentplatform
from agentplatform import types

REPO_ROOT = Path(__file__).resolve().parent.parent
BASELINE_ROOT = REPO_ROOT / "benchmarks" / "csp-baseline"
DATASETS_ROOT = BASELINE_ROOT / "datasets"
AGENT_INFO_PATH = BASELINE_ROOT / "gcp_agent_info.json"

ALL_DATASETS = [
    "01-classification-binary",
    "02-classification-multiclass",
    "03-extraction-structured",
    "04-qa-closed",
    "05-qa-open",
    "06-translation",
    "07-summarization",
    "08-generation-open",
    "09-rag",
    "10-agent",
]


def metrics_for(dataset_name: str) -> list[Any]:
    R = types.RubricMetric
    mapping: dict[str, list[Any]] = {
        "01-classification-binary": [
            types.Metric(name="exact_match"),
            R.FINAL_RESPONSE_MATCH(version="v4"),
        ],
        "02-classification-multiclass": [
            types.Metric(name="exact_match"),
            R.FINAL_RESPONSE_MATCH(version="v4"),
        ],
        "03-extraction-structured": [
            R.FINAL_RESPONSE_MATCH(version="v4"),
            R.INSTRUCTION_FOLLOWING(version="v2"),
        ],
        "04-qa-closed": [
            R.FINAL_RESPONSE_MATCH(version="v4"),
            R.GENERAL_QUALITY(version="v2"),
        ],
        "05-qa-open": [
            R.FINAL_RESPONSE_MATCH(version="v4"),
            R.GENERAL_QUALITY(version="v2"),
        ],
        "06-translation": [
            R.FINAL_RESPONSE_MATCH(version="v4"),
            R.INSTRUCTION_FOLLOWING(version="v2"),
            R.GENERAL_QUALITY(version="v2"),
        ],
        "07-summarization": [
            R.FINAL_RESPONSE_MATCH(version="v4"),
            R.INSTRUCTION_FOLLOWING(version="v2"),
            R.GENERAL_QUALITY(version="v2"),
        ],
        "08-generation-open": [
            R.FINAL_RESPONSE_MATCH(version="v4"),
            R.INSTRUCTION_FOLLOWING(version="v2"),
            R.GENERAL_QUALITY(version="v2"),
        ],
        "09-rag": [
            R.FINAL_RESPONSE_MATCH(version="v4"),
            R.GROUNDING(version="v3"),
            R.GENERAL_QUALITY(version="v2"),
        ],
        "10-agent": [
            R.FINAL_RESPONSE_MATCH(version="v4"),
            R.FINAL_RESPONSE_QUALITY(version="v2"),
            R.TOOL_USE_QUALITY(version="v2"),
        ],
    }
    return mapping[dataset_name]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def serialize_metric_result(mr: Any) -> dict[str, Any]:
    verdicts = None
    if getattr(mr, "rubric_verdicts", None):
        verdicts = [v.model_dump(mode="json", exclude_none=True) for v in mr.rubric_verdicts]
    return {
        "metric_name": getattr(mr, "metric_name", None),
        "score": getattr(mr, "score", None),
        "explanation": getattr(mr, "explanation", None),
        "rubric_verdicts": verdicts,
        "error_message": getattr(mr, "error_message", None),
    }


def evaluate_dataset(
    client: agentplatform.Client,
    dataset_name: str,
    qps: float,
    limit: int | None = None,
) -> dict[str, Any]:
    ds_dir = DATASETS_ROOT / dataset_name
    byoi_path = ds_dir / "gcp" / "byoi.jsonl"
    answer_key = load_jsonl(ds_dir / "answer_key.jsonl")
    df = pd.read_json(byoi_path, lines=True)
    if limit is not None:
        df = df.head(limit).copy()
        answer_key = answer_key[:limit]

    if dataset_name == "10-agent" and "intermediate_events" in df.columns:
        def _add_author(events: Any) -> Any:
            if not isinstance(events, list):
                return events
            fixed = []
            for ev in events:
                if isinstance(ev, dict) and not ev.get("author"):
                    role = (ev.get("content") or {}).get("role")
                    ev = {**ev, "author": "it_service_desk" if role == "model" else "user"}
                fixed.append(ev)
            return fixed
        df["intermediate_events"] = df["intermediate_events"].apply(_add_author)

    eval_ds = types.EvaluationDataset(eval_dataset_df=df)
    metrics = metrics_for(dataset_name)
    kwargs: dict[str, Any] = {}
    if dataset_name == "10-agent":
        agent_info_dict = json.loads(AGENT_INFO_PATH.read_text(encoding="utf-8"))
        kwargs["agent_info"] = types.evals.AgentInfo.model_validate(agent_info_dict)

    config = types.EvaluateMethodConfig(
        evaluation_service_qps=qps,
        allow_cross_region_model=True,
    )
    t0 = time.time()
    result = client.evals.evaluate(
        dataset=eval_ds,
        metrics=metrics,
        config=config,
        **kwargs,
    )
    elapsed = round(time.time() - t0, 2)

    summary_metrics = []
    for sm in result.summary_metrics or []:
        summary_metrics.append(sm.model_dump(mode="json", exclude_none=True))

    case_rows: list[dict[str, Any]] = []
    by_idx: dict[int, Any] = {}
    for ecr in result.eval_case_results or []:
        idx = ecr.eval_case_index if ecr.eval_case_index is not None else len(by_idx)
        by_idx[idx] = ecr

    for idx, key in enumerate(answer_key):
        ecr = by_idx.get(idx)
        m_out: dict[str, Any] = {}
        if ecr and ecr.response_candidate_results:
            rcr = ecr.response_candidate_results[0]
            for mname, mr in (rcr.metric_results or {}).items():
                m_out[mname] = serialize_metric_result(mr)
        case_rows.append(
            {
                "index": idx,
                "id": key["id"],
                "line": key["line"],
                "lang": key["lang"],
                "expected_verdict": key["expected_verdict"],
                "defect": key["defect"],
                "metrics": m_out,
            }
        )

    return {
        "dataset": dataset_name,
        "num_cases": len(case_rows),
        "elapsed_sec": elapsed,
        "summary_metrics": summary_metrics,
        "cases": case_rows,
    }


def infer_threshold(scores: list[float]) -> float:
    """Detect whether metric is 0-1 (pass >= 1.0, i.e. all rubrics passed) or 1-5 (pass >= 4.0)."""
    if not scores:
        return 1.0
    max_s = max(scores)
    if max_s > 1.05:
        # 1-5 Likert scale (e.g. QUESTION_ANSWERING_QUALITY, SUMMARIZATION_QUALITY)
        return 4.0
    # 0-1 rubric / binary / match score: 1.0 = all rubrics passed or exact match
    return 1.0


def compute_stats(cases: list[dict[str, Any]], metric_name: str, threshold: float) -> dict[str, Any]:
    tp = tn = fp = fn = err = 0
    pass_scores: list[float] = []
    fail_scores: list[float] = []
    defect_caught: dict[str, int] = defaultdict(int)
    defect_total: dict[str, int] = defaultdict(int)

    for c in cases:
        m = c["metrics"].get(metric_name)
        if not m or m.get("score") is None:
            err += 1
            continue
        score = float(m["score"])
        pred_pass = score >= threshold
        exp_pass = c["expected_verdict"] == "pass"
        if exp_pass:
            pass_scores.append(score)
            if pred_pass:
                tp += 1
            else:
                fn += 1
        else:
            fail_scores.append(score)
            defect = c.get("defect") or "unknown"
            defect_total[defect] += 1
            if not pred_pass:
                tn += 1
                defect_caught[defect] += 1
            else:
                fp += 1

    scored = tp + tn + fp + fn
    acc = (tp + tn) / scored if scored else 0.0
    tpr = tp / (tp + fn) if (tp + fn) else 0.0  # good responses passed
    tnr = tn / (tn + fp) if (tn + fp) else 0.0  # defects caught
    bal_acc = (tpr + tnr) / 2.0 if scored else 0.0

    return {
        "threshold": threshold,
        "scored": scored,
        "errors": err,
        "tp_good_passed": tp,
        "fn_good_rejected": fn,
        "tn_defects_caught": tn,
        "fp_defects_missed": fp,
        "accuracy": round(acc, 4),
        "tpr_good_pass_rate": round(tpr, 4),
        "tnr_defect_catch_rate": round(tnr, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "mean_score_good": round(sum(pass_scores) / len(pass_scores), 4) if pass_scores else None,
        "mean_score_defect": round(sum(fail_scores) / len(fail_scores), 4) if fail_scores else None,
        "defects": {
            d: {"caught": defect_caught[d], "total": defect_total[d]}
            for d in sorted(defect_total)
        },
    }


def build_report(all_results: list[dict[str, Any]], project: str, location: str) -> tuple[dict[str, Any], str]:
    summary: dict[str, Any] = {
        "project": project,
        "location": location,
        "datasets": {},
    }
    lines: list[str] = [
        "# GCP Vertex AI Gen AI Offline Eval Report (`csp-baseline`)",
        "",
        f"- **GCP Project**: `{project}`",
        f"- **Location**: `{location}`",
        f"- **Datasets evaluated**: {len(all_results)} ({sum(r['num_cases'] for r in all_results)} cases total)",
        "",
        "## Overview by Dataset & Metric",
        "",
        "| Dataset | Metric | Scale / Thresh | Scored (Err) | Mean (Good / Defect) | Good Pass (TPR) | Defects Caught (TNR) | Accuracy | Bal. Acc |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]

    for res in all_results:
        ds = res["dataset"]
        cases = res["cases"]
        metric_names = sorted({m for c in cases for m in c["metrics"].keys()})
        ds_summary: dict[str, Any] = {
            "num_cases": res["num_cases"],
            "elapsed_sec": res["elapsed_sec"],
            "metrics": {},
        }
        for mname in metric_names:
            all_scores = [
                float(c["metrics"][mname]["score"])
                for c in cases
                if mname in c["metrics"] and c["metrics"][mname].get("score") is not None
            ]
            thresh = infer_threshold(all_scores)
            scale = "1–5" if (all_scores and max(all_scores) > 1.05) else "0–1"
            overall = compute_stats(cases, mname, thresh)
            zh = compute_stats([c for c in cases if c["lang"] == "zh-TW"], mname, thresh)
            en = compute_stats([c for c in cases if c["lang"] == "en"], mname, thresh)
            ds_summary["metrics"][mname] = {
                "scale": scale,
                "overall": overall,
                "zh-TW": zh,
                "en": en,
            }
            mg = f"{overall['mean_score_good']:.2f}" if overall["mean_score_good"] is not None else "N/A"
            md = f"{overall['mean_score_defect']:.2f}" if overall["mean_score_defect"] is not None else "N/A"
            lines.append(
                f"| `{ds}` | `{mname}` | {scale} (≥{thresh}) | {overall['scored']} ({overall['errors']}) | "
                f"{mg} / {md} | "
                f"{overall['tp_good_passed']}/{overall['tp_good_passed'] + overall['fn_good_rejected']} ({overall['tpr_good_pass_rate']:.0%}) | "
                f"{overall['tn_defects_caught']}/{overall['tn_defects_caught'] + overall['fp_defects_missed']} ({overall['tnr_defect_catch_rate']:.0%}) | "
                f"{overall['accuracy']:.1%} | {overall['balanced_accuracy']:.1%} |"
            )
        summary["datasets"][ds] = ds_summary

    lines.extend([
        "",
        "## Language Split (`zh-TW` vs `en`)",
        "",
        "| Dataset | Metric | zh-TW Good Pass (TPR) | zh-TW Defects Caught (TNR) | en Good Pass (TPR) | en Defects Caught (TNR) |",
        "| --- | --- | --- | --- | --- | --- |",
    ])
    for res in all_results:
        ds = res["dataset"]
        for mname, info in summary["datasets"][ds]["metrics"].items():
            zh, en = info["zh-TW"], info["en"]
            lines.append(
                f"| `{ds}` | `{mname}` | "
                f"{zh['tp_good_passed']}/{zh['tp_good_passed'] + zh['fn_good_rejected']} ({zh['tpr_good_pass_rate']:.0%}) | "
                f"{zh['tn_defects_caught']}/{zh['tn_defects_caught'] + zh['fp_defects_missed']} ({zh['tnr_defect_catch_rate']:.0%}) | "
                f"{en['tp_good_passed']}/{en['tp_good_passed'] + en['fn_good_rejected']} ({en['tpr_good_pass_rate']:.0%}) | "
                f"{en['tn_defects_caught']}/{en['tn_defects_caught'] + en['fp_defects_missed']} ({en['tnr_defect_catch_rate']:.0%}) |"
            )

    lines.extend(["", "## Defect Catch Breakdown", ""])
    for res in all_results:
        ds = res["dataset"]
        lines.append(f"### `{ds}`")
        for mname, info in summary["datasets"][ds]["metrics"].items():
            defects = info["overall"]["defects"]
            parts = [f"`{d}`: {v['caught']}/{v['total']}" for d, v in defects.items()]
            lines.append(f"- **`{mname}`** (thresh ≥{info['overall']['threshold']}): " + ", ".join(parts))
        lines.append("")

    return summary, "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", default=os.environ.get("GOOGLE_CLOUD_PROJECT", "csp-baseline-eval-2026"))
    p.add_argument("--location", default=os.environ.get("GOOGLE_CLOUD_LOCATION", "us-central1"))
    p.add_argument("--datasets", nargs="*", default=ALL_DATASETS)
    p.add_argument("--out", default=str(REPO_ROOT / "out" / "gcp-offline-eval"))
    p.add_argument("--qps", type=float, default=5.0)
    p.add_argument("--limit", type=int, default=None, help="Optional max cases per dataset for smoke testing")
    p.add_argument("--overwrite", action="store_true", help="Re-run even if per-dataset result file exists")
    args = p.parse_args()

    os.environ["GOOGLE_CLOUD_PROJECT"] = args.project
    os.environ["GOOGLE_CLOUD_QUOTA_PROJECT"] = args.project

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    client: agentplatform.Client | None = None

    all_results: list[dict[str, Any]] = []
    for ds_name in args.datasets:
        ds_out = out_dir / f"{ds_name}.results.json"
        if ds_out.exists() and not args.overwrite and args.limit is None:
            print(f"[SKIP] {ds_name} (already exists at {ds_out})", flush=True)
            all_results.append(json.loads(ds_out.read_text(encoding="utf-8")))
            continue

        if client is None:
            client = agentplatform.Client(project=args.project, location=args.location)
        print(f"[RUN ] {ds_name} (project={args.project}, location={args.location}, qps={args.qps})...", flush=True)
        res = evaluate_dataset(client, ds_name, qps=args.qps, limit=args.limit)
        ds_out.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        err_count = sum(
            1
            for c in res["cases"]
            for m in c["metrics"].values()
            if m.get("error_message") or m.get("score") is None
        )
        print(f"[DONE] {ds_name}: {res['num_cases']} cases in {res['elapsed_sec']}s (metric errors: {err_count})", flush=True)
        all_results.append(res)

    summary, report_md = build_report(all_results, args.project, args.location)
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out_dir / "report.md").write_text(report_md, encoding="utf-8")
    print(f"\nWrote summary to {out_dir / 'summary.json'} and report to {out_dir / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()
