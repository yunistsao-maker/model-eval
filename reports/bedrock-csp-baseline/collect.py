"""Download the Bedrock evaluation job outputs listed in jobs.json and turn them into report data.

Usage: python collect.py               # jobs.json        -> results/<ds>.<kind>.json
       python collect.py --tag gpt55   # jobs.gpt55.json  -> results/gpt55/<ds>.<kind>.json
"""
import json, os, pathlib, statistics, boto3

HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE.parent.parent / "benchmarks" / "csp-baseline" / "datasets"
RES = HERE / "results"
BUCKET = os.environ["BEDROCK_EVAL_BUCKET"]

# A score counts as "pass" when it reaches this value on Bedrock's normalised 0-1 scale.
# Correctness is 3-point (0 / 0.5 / 1), FollowingInstructions is yes / no, the rest are 5- or 7-point scales.
PASS_AT = {"Builtin.Correctness": 1.0, "Builtin.FollowingInstructions": 1.0, "Builtin.Completeness": 0.75,
           "Builtin.Faithfulness": 0.75, "Builtin.Helpfulness": 0.67, "Builtin.ProfessionalStyleAndTone": 0.75,
           "csp_verdict": 1.0}


def prompt_of(rec):
    if "conversationTurns" in rec:
        return rec["conversationTurns"][0]["prompt"]["content"][0]["text"]
    return rec["prompt"]


def response_of(out):
    if "conversationTurns" in out.get("inputRecord", {}):
        return out["inputRecord"]["conversationTurns"][0]["output"]["text"]
    mr = out.get("modelResponses") or out.get("inputRecord", {}).get("modelResponses") or [{}]
    return mr[0].get("response")


def download(br, s3, job):
    arn = job["response"]["jobArn"]
    d = br.get_evaluation_job(jobIdentifier=arn)
    d.pop("ResponseMetadata", None)
    status = d["status"]
    if status != "Completed":
        return status, d, None
    job_id = arn.rsplit("/", 1)[1]
    keys = []
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=f"csp-baseline/output/{job['request']['jobName']}/{job_id}/"):
        keys += [o["Key"] for o in page.get("Contents", [])]
    lines = []
    for k in keys:
        if k.endswith("_output.jsonl"):
            lines += [json.loads(l) for l in s3.get_object(Bucket=BUCKET, Key=k)["Body"].read().decode("utf-8").splitlines() if l.strip()]
    return status, d, {"keys": keys, "records": lines}


def score_rows(ds, kind, records, input_rows):
    key = [json.loads(l) for l in open(DATA / ds / "answer_key.jsonl", encoding="utf-8")]
    cases = [json.loads(l) for l in open(DATA / ds / "cases.jsonl", encoding="utf-8")]
    idx = {prompt_of(r): i for i, r in enumerate(input_rows)}
    rows = [None] * len(input_rows)
    for rec in records:
        if "inputRecord" not in rec and "conversationTurns" in rec:   # RAG evaluation output layout
            t = rec["conversationTurns"][0]
            rec = {"inputRecord": {"prompt": t["inputRecord"]["prompt"]["content"][0]["text"]},
                   "automatedEvaluationResult": {"scores": t.get("results", [])},
                   "modelResponses": [{"response": t["output"]["text"]}]}
        i = idx.get(prompt_of(rec["inputRecord"]))
        if i is None:
            continue
        scores = {}
        for s in rec.get("automatedEvaluationResult", {}).get("scores", []):
            ed = (s.get("evaluatorDetails") or [{}])[0]
            scores[s["metricName"]] = {"value": s.get("result"), "explanation": ed.get("explanation")}
        ref = input_rows[i].get("referenceResponse") or input_rows[i].get("conversationTurns", [{}])[0].get("referenceResponses", [{}])[0].get("content", [{}])[0].get("text")
        rows[i] = {"line": i + 1, "id": cases[i]["id"], "lang": cases[i]["tags"]["lang"], "prompt": prompt_of(input_rows[i]),
                   "reference": ref, "response": response_of(rec), "scores": scores,
                   "expected": key[i]["expected_verdict"] if kind == "ctl" else None,
                   "defect": key[i]["defect"] if kind == "ctl" else None}
    return rows


def summarise(rows, metrics):
    rows = [r for r in rows if r]
    out = {"n": len(rows), "metrics": {}, "by_lang": {}}

    def agg(rs):
        m = {}
        for name in metrics:
            vals = [r["scores"].get(name, {}).get("value") for r in rs]
            vals = [v for v in vals if v is not None]
            th = PASS_AT.get(name)
            m[name] = {"mean": round(statistics.mean(vals), 3) if vals else None, "n": len(vals),
                       "pass_rate": round(sum(v >= th for v in vals) / len(vals), 3) if vals and th is not None else None}
        return m

    out["metrics"] = agg(rows)
    for lang in sorted({r["lang"] for r in rows}):
        out["by_lang"][lang] = agg([r for r in rows if r["lang"] == lang])
    if rows and rows[0]["expected"] is not None:
        c = {"tp": 0, "fn": 0, "tn": 0, "fp": 0, "missing": 0}
        for r in rows:
            v = r["scores"].get("csp_verdict", {}).get("value")
            if v is None:
                c["missing"] += 1; continue
            judged = "pass" if v >= 1 else "fail"
            r["judged"] = judged
            r["agree"] = judged == r["expected"]
            # positive class = a defect (expected fail)
            if r["expected"] == "fail":
                c["tp" if judged == "fail" else "fn"] += 1
            else:
                c["tn" if judged == "pass" else "fp"] += 1
        n = c["tp"] + c["fn"] + c["tn"] + c["fp"]
        c["agreement"] = round((c["tp"] + c["tn"]) / n, 3) if n else None
        c["defect_recall"] = round(c["tp"] / (c["tp"] + c["fn"]), 3) if c["tp"] + c["fn"] else None
        c["false_reject_rate"] = round(c["fp"] / (c["fp"] + c["tn"]), 3) if c["fp"] + c["tn"] else None
        out["answer_key"] = c
        # Same comparison for Builtin.Correctness, to show what the built-in metric alone would catch
        cc = {"tp": 0, "fn": 0, "tn": 0, "fp": 0}
        for r in rows:
            v = r["scores"].get("Builtin.Correctness", {}).get("value")
            if v is None:
                continue
            judged = "pass" if v >= 1 else "fail"
            if r["expected"] == "fail":
                cc["tp" if judged == "fail" else "fn"] += 1
            else:
                cc["tn" if judged == "pass" else "fp"] += 1
        n = sum(cc.values())
        cc["agreement"] = round((cc["tp"] + cc["tn"]) / n, 3) if n else None
        out["answer_key_correctness"] = cc
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="")
    tag = ap.parse_args().tag
    global RES
    if tag:
        RES = HERE / "results" / tag
    sess = boto3.Session(region_name="us-east-1")
    br, s3 = sess.client("bedrock"), sess.client("s3")
    jobs = json.loads((HERE / (f"jobs.{tag}.json" if tag else "jobs.json")).read_text())
    RES.mkdir(parents=True, exist_ok=True)
    report = {"jobs": []}
    for job in sorted(jobs, key=lambda j: (j["ds"], j["kind"])):
        if "jobArn" not in job["response"]:
            print("not submitted", job["ds"], job["kind"]); continue
        status, detail, out = download(br, s3, job)
        print(f"{job['ds']:30} {job['kind']}  {status}")
        if out is None:
            continue
        s3_in = job["request"]["evaluationConfig"]["automated"]["datasetMetricConfigs"][0]["dataset"]["datasetLocation"]["s3Uri"]
        input_rows = [json.loads(l) for l in s3.get_object(Bucket=BUCKET, Key=s3_in.split(BUCKET + "/")[1])["Body"].read().decode("utf-8").splitlines() if l.strip()]
        metrics = job["request"]["evaluationConfig"]["automated"]["datasetMetricConfigs"][0]["metricNames"]
        rows = score_rows(job["ds"], job["kind"], out["records"], input_rows)
        summ = summarise(rows, metrics)
        entry = {"ds": job["ds"], "kind": job["kind"], "request": job["request"], "create_response": job["response"],
                 "get_response": detail, "output_keys": out["keys"], "sample_output_record": next((r for r in out["records"] if prompt_of(r.get("inputRecord") or {"prompt": r["conversationTurns"][0]["inputRecord"]["prompt"]["content"][0]["text"]}) == prompt_of(input_rows[0])), None),
                 "sample_input_record": input_rows[0], "metrics": metrics, "summary": summ, "rows": rows}
        (RES / f"{job['ds']}.{job['kind']}.json").write_text(json.dumps(entry, ensure_ascii=False, indent=1, default=str))
        print("   ", json.dumps(summ.get("answer_key") or {k: v["mean"] for k, v in summ["metrics"].items()}))


if __name__ == "__main__":
    main()
