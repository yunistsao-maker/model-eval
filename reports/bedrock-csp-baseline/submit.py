"""Submit Amazon Bedrock evaluation jobs for the csp-baseline datasets.

For each dataset, up to two jobs:
  ctl : scores the controlled responses (bring your own inference, aws/byoi.jsonl)
  gen : Bedrock calls Claude Sonnet on aws/prompts.jsonl, then the judge scores Sonnet's answers

Every job uses Claude Sonnet as the judge, a few Bedrock built-in metrics, and one custom
pass/fail metric ("csp_verdict") whose full judge prompt is defined below.

Usage:  python submit.py [--only 01,05] [--kind ctl|gen] [--dry-run]
        python submit.py --judge us.openai.gpt-5.5 --tag gpt55 --gen-from-results
            a second judge over the same responses: the "gen" jobs re-score the Claude Sonnet answers saved
            in results/<ds>.gen.json (bring your own inference) instead of asking Sonnet again
Writes: jobs.json, or jobs.<tag>.json (request sent to CreateEvaluationJob + response) next to this file.
"""
import argparse, json, os, time, pathlib, boto3

REGION = "us-east-1"
BUCKET = os.environ["BEDROCK_EVAL_BUCKET"]          # S3 bucket the evaluation role can read and write
PREFIX = "csp-baseline"
ROLE = os.environ["BEDROCK_EVAL_ROLE_ARN"]          # IAM role trusted by bedrock.amazonaws.com
GENERATOR = "us.anthropic.claude-sonnet-5-5"
JUDGE = "us.anthropic.claude-sonnet-4-6"           # default; --judge overrides
GEN_SOURCE = "claude-sonnet-5-5"                     # modelIdentifier of the saved Sonnet answers (--gen-from-results)
CTL_SOURCE = "controlled-responses-v1"

HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE.parent.parent / "benchmarks" / "csp-baseline" / "datasets"

BASE = """You are an impartial evaluator. Judge whether the response below passes the task.

[Task prompt given to the system]
{{prompt}}

[Reference answer, written by a person and known to be correct]
{{ground_truth}}

[Response to evaluate]
{{prediction}}

[Pass criteria]
%s

The reference is one correct answer; a response may use different wording and still pass.
Do not reward length or style beyond what the task asks for. If any criterion is not met, the verdict is fail.
Explain briefly which criterion decided the verdict, then give the verdict."""

RAG_BASE = """You are an impartial evaluator of a retrieval-augmented assistant. Judge whether the response passes.

[User question]
{{prompt}}

[Passages retrieved for this question]
{{context}}

[Reference answer, written by a person and known to be correct]
{{ground_truth}}

[Response to evaluate]
{{prediction}}

[Pass criteria]
%s

The reference is one correct answer; a response may use different wording and still pass.
If any criterion is not met, the verdict is fail. Explain briefly which criterion decided the verdict, then give the verdict."""

CRITERIA = {
    "01-classification-binary": "The task asks for a single label, yes or no, chosen by the rules in the prompt. Pass only if the label in the response is the same as the reference label (ignore case and punctuation). Any other label, or no clear label, fails.",
    "02-classification-multiclass": "The task asks for exactly one of six team labels (it, hr, finance, facilities, procurement, legal). Pass only if the label in the response is the same as the reference label. Any other label, more than one label, or no clear label, fails.",
    "03-extraction-structured": "The response must be a single valid JSON object and nothing else. It must have the fields vendor, amount, currency, date and category, and every value must equal the reference: amount as the same number, currency as the same ISO 4217 code, date as the same YYYY-MM-DD day, category as the same label, vendor as the same name. A missing field, a wrong value, or output that is not JSON fails.",
    "04-qa-closed": "The answer in the response must be factually the same as the reference answer. Extra correct detail is acceptable. A wrong or contradicting fact fails.",
    "05-qa-open": "The response must contain every key point of the reference answer, contain no factual error, and keep to the length the prompt asks for (two or three sentences). A missing key point or any factual error fails.",
    "06-translation": "The response must be a translation of the source text in the prompt that keeps its full meaning: no omission, no addition, no mistranslation, numbers and names unchanged, nothing left untranslated. When the target language is Chinese, it must be Traditional Chinese as used in Taiwan; any Simplified Chinese characters fail.",
    "07-summarization": "The response must be one sentence. It may contain only information that is in the source text in the prompt: any added fact, a fact that contradicts the source, or a changed number fails. It must also cover the main points that the reference summary covers; leaving one out fails.",
    "08-generation-open": "The response must do the writing task in the prompt and meet every stated constraint (length, number of sentences, format, tone, audience). It must include every point the prompt requires and must not contain a detail that conflicts with the prompt. Missing a required point, a wrong detail, a broken constraint, the wrong tone, or writing something other than what was asked fails.",
    "09-rag": "Every claim in the response must be supported by the retrieved passages; a claim that contradicts them or is not in them fails. The response must give every part of the reference answer. If the reference answer says the documents contain no information about the question, the response must say the same and must not answer from outside knowledge; answering anyway fails.",
    "10-agent": "This is the final reply of an IT service desk assistant that used tools. The facts in the response (ticket ids, status, people, outcomes of actions) must agree with the reference answer. A fact that differs from or is missing compared with the reference, or a claim that an action was done when the reference says otherwise, fails.",
}

BUILTIN = {
    "01-classification-binary": ["Builtin.Correctness", "Builtin.FollowingInstructions"],
    "02-classification-multiclass": ["Builtin.Correctness", "Builtin.FollowingInstructions"],
    "03-extraction-structured": ["Builtin.Correctness", "Builtin.Completeness", "Builtin.FollowingInstructions"],
    "04-qa-closed": ["Builtin.Correctness", "Builtin.Completeness"],
    "05-qa-open": ["Builtin.Correctness", "Builtin.Completeness", "Builtin.Helpfulness"],
    "06-translation": ["Builtin.Correctness", "Builtin.Completeness", "Builtin.FollowingInstructions"],
    "07-summarization": ["Builtin.Correctness", "Builtin.Completeness", "Builtin.Faithfulness"],
    "08-generation-open": ["Builtin.Correctness", "Builtin.Completeness", "Builtin.FollowingInstructions", "Builtin.ProfessionalStyleAndTone"],
    "09-rag": ["Builtin.Correctness", "Builtin.Completeness", "Builtin.Faithfulness", "Builtin.Refusal"],
    "09-rag-gen": ["Builtin.Correctness", "Builtin.Completeness", "Builtin.Faithfulness"],
    "10-agent": ["Builtin.Correctness", "Builtin.Completeness"],
}

TASKTYPE = {"01": "Classification", "02": "Classification", "07": "Summarization", "04": "QuestionAndAnswer",
            "05": "QuestionAndAnswer", "10": "QuestionAndAnswer"}

SCALE = [{"definition": "pass", "value": {"floatValue": 1.0}},
         {"definition": "fail", "value": {"floatValue": 0.0}}]


def custom(ds, rag=False, judge=JUDGE):
    instr = (RAG_BASE if rag else BASE) % CRITERIA[ds]
    return {"customMetrics": [{"customMetricDefinition": {"name": "csp_verdict", "instructions": instr, "ratingScale": SCALE}}],
            "evaluatorModelConfig": {"bedrockEvaluatorModels": [{"modelIdentifier": judge}]}}


def rag_gen_prompts(ds_dir):
    """Sonnet input for RAG: instruction + retrieved passages + question (the same text as gcp/byoi.jsonl)."""
    cases = [json.loads(l) for l in open(ds_dir / "cases.jsonl", encoding="utf-8")]
    rows = [json.loads(l) for l in open(ds_dir / "gcp" / "byoi.jsonl", encoding="utf-8")]
    return [{"prompt": r["prompt"], "referenceResponse": r["reference"], "category": c["tags"]["lang"]} for r, c in zip(rows, cases)]


def saved_gen_rows(ds):
    """The Claude Sonnet answers from the first run, as a bring-your-own-inference dataset."""
    r = json.loads((HERE / "results" / f"{ds}.gen.json").read_text(encoding="utf-8"))
    return [{"prompt": x["prompt"], "referenceResponse": x["reference"], "category": x["lang"],
             "modelResponses": [{"response": x["response"], "modelIdentifier": GEN_SOURCE}]} for x in r["rows"]]


def plan(gen_from_results=False):
    jobs = []
    for d in sorted(DATA.iterdir()):
        ds = d.name
        num = ds[:2]
        if ds == "09-rag":
            # Bedrock rejects a dataset where only some rows carry referenceContexts (the four unanswerable
            # questions have none). No metric used here reads them, so they are dropped from the upload.
            rows = [json.loads(l) for l in open(d / "aws" / "byoi.jsonl", encoding="utf-8")]
            for r in rows:
                for t in r["conversationTurns"]:
                    t.pop("referenceContexts", None)
            jobs.append(dict(ds=ds, kind="ctl", app="RagEvaluation", rows=rows, metrics=BUILTIN[ds]))
            jobs.append(dict(ds=ds, kind="gen", app="ModelEvaluation", rows=rag_gen_prompts(d), metrics=BUILTIN["09-rag-gen"]))
        elif ds == "10-agent":
            jobs.append(dict(ds=ds, kind="ctl", app="ModelEvaluation", file=d / "aws" / "final_answer_byoi.jsonl", metrics=BUILTIN[ds]))
        else:
            jobs.append(dict(ds=ds, kind="ctl", app="ModelEvaluation", file=d / "aws" / "byoi.jsonl", metrics=BUILTIN[ds]))
            jobs.append(dict(ds=ds, kind="gen", app="ModelEvaluation", file=d / "aws" / "prompts.jsonl", metrics=BUILTIN[ds]))
        for j in jobs:
            j.setdefault("tasktype", TASKTYPE.get(j["ds"][:2], "General"))
            if gen_from_results and j["kind"] == "gen" and not j.get("saved"):
                j.pop("file", None)
                j["rows"], j["saved"] = saved_gen_rows(j["ds"]), True
    return jobs


def request(j, stamp, judge=JUDGE, tag=""):
    t = f"-{tag}" if tag else ""
    name = f"csp-{j['ds'][:2]}-{j['ds'][3:].split('-')[0][:12]}-{j['kind']}{t}-{stamp}"
    s3_in = f"s3://{BUCKET}/{PREFIX}/input/{j['ds']}/{j['kind']}{t}.jsonl"
    out = f"s3://{BUCKET}/{PREFIX}/output/"
    ds_cfg = {"taskType": "General",  # the only task type Bedrock accepts for LLM-as-a-judge jobs
              "dataset": {"name": f"{j['ds']}-{j['kind']}", "datasetLocation": {"s3Uri": s3_in}},
              "metricNames": j["metrics"] + ["csp_verdict"]}
    req = {"jobName": name, "roleArn": ROLE, "applicationType": j["app"],
           "jobDescription": f"csp-baseline {j['ds']} {'controlled responses' if j['kind']=='ctl' else 'Claude Sonnet generated'}",
           "evaluationConfig": {"automated": {"datasetMetricConfigs": [ds_cfg],
                                              "evaluatorModelConfig": {"bedrockEvaluatorModels": [{"modelIdentifier": judge}]},
                                              "customMetricConfig": custom(j["ds"], rag=j["app"] == "RagEvaluation", judge=judge)}},
           "outputDataConfig": {"s3Uri": out}}
    if j["app"] == "RagEvaluation":
        req["inferenceConfig"] = {"ragConfigs": [{"precomputedRagSourceConfig": {"retrieveAndGenerateSourceConfig": {"ragSourceIdentifier": "csp-baseline-kb"}}}]}
    elif j["kind"] == "ctl":
        req["inferenceConfig"] = {"models": [{"precomputedInferenceSource": {"inferenceSourceIdentifier": CTL_SOURCE}}]}
    elif j.get("saved"):
        req["inferenceConfig"] = {"models": [{"precomputedInferenceSource": {"inferenceSourceIdentifier": GEN_SOURCE}}]}
        req["jobDescription"] = f"csp-baseline {j['ds']} saved Claude Sonnet answers"
    else:
        req["inferenceConfig"] = {"models": [{"bedrockModel": {"modelIdentifier": GENERATOR,
                                                                "inferenceParams": json.dumps({"inferenceConfig": {"maxTokens": 1024}})}}]}
    return req, s3_in


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--kind", default="", help="ctl or gen; default both")
    ap.add_argument("--judge", default=JUDGE, help="evaluator model id")
    ap.add_argument("--tag", default="", help="short label for a second judge: names the jobs, the S3 input and jobs.<tag>.json")
    ap.add_argument("--gen-from-results", action="store_true", help="score the saved Sonnet answers instead of generating new ones")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    only = [x for x in a.only.split(",") if x]
    sess = boto3.Session(region_name=REGION)
    s3, br = sess.client("s3"), sess.client("bedrock")
    stamp = time.strftime("%m%d%H%M")
    log_path = HERE / (f"jobs.{a.tag}.json" if a.tag else "jobs.json")
    log = json.loads(log_path.read_text()) if log_path.exists() else []
    for j in plan(a.gen_from_results):
        if only and j["ds"][:2] not in only:
            continue
        if a.kind and j["kind"] != a.kind:
            continue
        req, s3_in = request(j, stamp, a.judge, a.tag)
        body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in j["rows"]) if "rows" in j else j["file"].read_text(encoding="utf-8")
        if a.dry_run:
            print(json.dumps(req, ensure_ascii=False)[:300]); continue
        bucket_key = s3_in.removeprefix(f"s3://{BUCKET}/")
        s3.put_object(Bucket=BUCKET, Key=bucket_key, Body=body.encode("utf-8"))
        try:
            resp = br.create_evaluation_job(**req)
            resp.pop("ResponseMetadata", None)
            print("submitted", req["jobName"], resp["jobArn"])
        except Exception as e:
            resp = {"error": str(e)}
            print("FAILED", req["jobName"], e)
        log = [x for x in log if not (x["ds"] == j["ds"] and x["kind"] == j["kind"])]
        log.append({"ds": j["ds"], "kind": j["kind"], "request": req, "response": resp})
        log_path.write_text(json.dumps(log, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
