"""Use a Bedrock model that evaluation jobs cannot use as a judge (GPT 5.5 in this account) through the Converse API.

It scores the controlled responses (aws/byoi.jsonl; 10-agent: aws/final_answer_byoi.jsonl) with exactly the
csp_verdict judge prompt of submit.py. Bedrock's built-in metric prompts are internal to AWS and are not reproduced.

Why not an evaluation job: with evaluatorModelIdentifier "openai.gpt-5.5" the job is accepted but fails with
"You don't have access to the specified evaluator model" (the model is only invocable through an inference
profile), and the inference profile ids are rejected as invalid evaluator identifiers.

Usage:  python judge_converse.py --model us.openai.gpt-5.5 --tag gpt55 [--only 01,05]
Writes: results/<tag>/<ds>.ctl.json, in the same shape as collect.py, so build_report.py can show it.
"""
import argparse, json, os, pathlib, re, time, concurrent.futures as cf
import boto3
from botocore.config import Config

os.environ.setdefault("BEDROCK_EVAL_BUCKET", "unused")       # submit.py and collect.py read these at import
os.environ.setdefault("BEDROCK_EVAL_ROLE_ARN", "unused")
import submit, collect  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
DATA = submit.DATA

# Bedrock appends its own output-format instruction to a custom metric; this is ours for the Converse call.
FORMAT = ('\n\nRespond with one JSON object and nothing else, in this form:\n'
          '{"explanation": "<one short paragraph>", "verdict": "pass"}  or  {"explanation": "...", "verdict": "fail"}')


def records(ds):
    d = DATA / ds
    f = d / "aws" / ("final_answer_byoi.jsonl" if ds == "10-agent" else "byoi.jsonl")
    out = []
    for line in open(f, encoding="utf-8"):
        r = json.loads(line)
        if "conversationTurns" in r:  # RAG: question, retrieved passages, reference, response
            t = r["conversationTurns"][0]
            out.append({"input": r, "prompt": t["prompt"]["content"][0]["text"], "reference": t["referenceResponses"][0]["content"][0]["text"],
                        "response": t["output"]["text"],
                        "context": "\n\n".join(f"[{p['name']}] {p['content']['text']}" for p in t["output"]["retrievedPassages"]["retrievalResults"])})
        else:
            out.append({"input": r, "prompt": r["prompt"], "reference": r["referenceResponse"], "response": r["modelResponses"][0]["response"]})
    return out


def fill(template, rec):
    return (template.replace("{{prompt}}", rec["prompt"]).replace("{{ground_truth}}", rec["reference"])
            .replace("{{prediction}}", rec["response"]).replace("{{context}}", rec.get("context", "")))


def parse(text):
    m = re.search(r"\{.*\}", text, re.S)
    try:
        j = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        j = {}
    v = str(j.get("verdict", "")).strip().lower()
    if v not in ("pass", "fail"):
        v = "pass" if re.search(r'"verdict"\s*:\s*"pass"', text) else "fail" if re.search(r'"verdict"\s*:\s*"fail"', text) else None
    return v, j.get("explanation") or text.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--only", default="")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    client = boto3.Session(region_name=submit.REGION).client("bedrock-runtime", config=Config(retries={"max_attempts": 8, "mode": "adaptive"}, read_timeout=300))
    out_dir = HERE / "results" / a.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    only = [x for x in a.only.split(",") if x]
    key_lines = lambda ds: [json.loads(l) for l in open(DATA / ds / "answer_key.jsonl", encoding="utf-8")]
    cases_of = lambda ds: [json.loads(l) for l in open(DATA / ds / "cases.jsonl", encoding="utf-8")]

    for d in sorted(DATA.iterdir()):
        ds = d.name
        if only and ds[:2] not in only:
            continue
        rag = ds == "09-rag"
        template = (submit.RAG_BASE if rag else submit.BASE) % submit.CRITERIA[ds]
        recs = records(ds)

        def judge(rec):
            req = {"modelId": a.model, "messages": [{"role": "user", "content": [{"text": fill(template, rec) + FORMAT}]}],
                   "inferenceConfig": {"maxTokens": a.max_tokens}}
            for attempt in range(3):
                resp = client.converse(**req)
                text = "".join(b.get("text", "") for b in resp["output"]["message"]["content"])
                verdict, expl = parse(text)
                if verdict:
                    break
            return req, resp, text, verdict, expl

        t0 = time.time()
        with cf.ThreadPoolExecutor(a.workers) as ex:
            results = list(ex.map(judge, recs))
        secs = round(time.time() - t0, 1)
        key, cases = key_lines(ds), cases_of(ds)
        rows = []
        for i, (rec, (req, resp, text, verdict, expl)) in enumerate(zip(recs, results)):
            rows.append({"line": i + 1, "id": cases[i]["id"], "lang": cases[i]["tags"]["lang"], "prompt": rec["prompt"], "reference": rec["reference"],
                         "response": rec["response"],
                         "scores": {"csp_verdict": {"value": None if verdict is None else 1.0 if verdict == "pass" else 0.0, "explanation": expl}},
                         "expected": key[i]["expected_verdict"], "defect": key[i]["defect"]})
        summ = collect.summarise(rows, ["csp_verdict"])
        summ.pop("answer_key_correctness", None)
        req0, resp0, text0, _, _ = results[0]
        resp0 = {k: v for k, v in resp0.items() if k != "ResponseMetadata"}
        for b in resp0["output"]["message"]["content"]:
            if "reasoningContent" in b:
                b["reasoningContent"] = {"redactedContent": "<encrypted reasoning, omitted>"}
        tokens = {k: sum(r[1]["usage"].get(k, 0) for r in results) for k in ("inputTokens", "outputTokens")}
        entry = {"ds": ds, "kind": "ctl", "method": "converse", "judge_model": a.model, "judge_prompt": template, "output_format": FORMAT.strip(),
                 "metrics": ["csp_verdict"], "summary": summ, "rows": rows, "seconds": secs, "tokens": tokens,
                 "sample_input_record": recs[0]["input"], "converse_request": req0, "converse_response": resp0}
        (out_dir / f"{ds}.ctl.json").write_text(json.dumps(entry, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        print(f"{ds:30} {json.dumps(summ['answer_key'])}  {secs}s {tokens}", flush=True)


if __name__ == "__main__":
    main()
