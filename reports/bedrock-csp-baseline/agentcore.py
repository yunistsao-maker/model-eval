"""Score the 30 controlled agent sessions of 10-agent with Amazon Bedrock AgentCore Evaluations.

One Evaluate call per session per evaluator. Writes results/10-agent.agentcore.json.
"""
import json, pathlib, boto3

HERE = pathlib.Path(__file__).resolve().parent
SRC = HERE.parent.parent / "benchmarks" / "csp-baseline" / "datasets" / "10-agent" / "aws" / "byoi_sessions.jsonl"
EVALUATORS = ["Builtin.Correctness", "Builtin.GoalSuccessRate", "Builtin.TrajectoryExactOrderMatch", "Builtin.TrajectoryInOrderMatch"]


def main():
    client = boto3.Session(region_name="us-east-1").client("bedrock-agentcore")
    out, sample = [], None
    for line in open(SRC, encoding="utf-8"):
        s = json.loads(line)
        row = {"scenario_id": s["scenario_id"], "lang": s["lang"], "scores": {}}
        for ev in EVALUATORS:
            req = {"evaluatorId": ev, "evaluationInput": {"sessionSpans": s["sessionSpans"]},
                   "evaluationReferenceInputs": s["evaluationReferenceInputs"]}
            try:
                resp = client.evaluate(**req)
                resp.pop("ResponseMetadata", None)
                r = resp["evaluationResults"][0]
                row["scores"][ev] = {"value": r.get("value"), "label": r.get("label"), "explanation": r.get("explanation"),
                                     "error": r.get("errorMessage")}
                if sample is None:
                    sample = {"request": {**req, "evaluationInput": {"sessionSpans": f"<{len(s['sessionSpans'])} OpenTelemetry spans>"}},
                              "request_first_span": s["sessionSpans"][0], "response": resp}
            except Exception as e:
                row["scores"][ev] = {"value": None, "label": None, "explanation": None, "error": str(e)}
        print(row["scenario_id"], {k.split(".")[1]: v["value"] for k, v in row["scores"].items()}, flush=True)
        out.append(row)
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "10-agent.agentcore.json").write_text(json.dumps({"evaluators": EVALUATORS, "rows": out, "sample": sample},
                                                                          ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
