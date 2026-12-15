"""Build the three-cloud baseline datasets from the rows in source/.

    python benchmarks/csp-baseline/build.py            # rewrites datasets/, kb/ and tools.json
    python benchmarks/csp-baseline/build.py --runs out/qa-open/runs.jsonl --dataset 05-qa-open --name claude-haiku
                                                       # also writes byoi.<name>.jsonl files from real model outputs

Ten datasets, 30 cases each (rows 1-20 Traditional Chinese, 21-30 English). Each dataset is written as

    cases.jsonl               expectations, in this repository's common format
    runs.controlled.jsonl     one hand-written response per case; about a third carry a known defect
    answer_key.jsonl          for every case: is the controlled response acceptable, and which defect it has
    taskspec.yaml             lets `aief run` score the same files locally
    aws/  azure/  gcp/        the same cases in each cloud's input format, without and with responses

datasets/10-agent/aws/byoi_sessions.jsonl is written by tools/make_agentcore_sessions.py, which needs the Strands and
AgentCore SDKs; this script keeps that file as it is. Run the tool again after changing the agent rows.

Nothing here calls a model or a cloud service.
"""
from __future__ import annotations

import argparse
import copy
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "source"))

import closed  # noqa: E402
import qa  # noqa: E402
import systems  # noqa: E402
import text  # noqa: E402

CONTROLLED = "controlled-responses-v1"      # the identifier every cloud file uses for the hand-written responses
KB_ID = "csp-baseline-kb"


def dumps(obj) -> str:
    return json.dumps(obj, ensure_ascii=False)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(dumps(r) + "\n" for r in rows), encoding="utf-8")


def base(prefix: str, i: int, lang: str, task: str, scenario: str = "model") -> dict:
    return {"id": f"{prefix}-{i:02d}", "lang": "zh-TW" if lang == "zh" else "en", "task": task, "scenario": scenario, "system": None,
            "case_ref": {}, "rubric": None, "contexts": [], "gold": [], "calls": [], "expected_calls": [], "context_source": None}


# ---------- one record per case: everything any output format needs -------------------------------------

def records_binary() -> list[dict]:
    out = []
    for i, (lang, msg, label) in enumerate(closed.BINARY, 1):
        r = base("bin", i, lang, "classification.binary")
        bad = i in closed.BINARY_BAD
        r.update(prompt=closed.BINARY_PROMPT[lang].format(text=msg), reference=label, case_ref={"label": label},
                 response=("no" if label == "yes" else "yes") if bad else label, defect="wrong_label" if bad else "")
        out.append(r)
    return out


def records_multi() -> list[dict]:
    out = []
    for i, (lang, msg, label) in enumerate(closed.MULTI, 1):
        r = base("mc", i, lang, "classification.multiclass")
        wrong = closed.MULTI_BAD.get(i)
        r.update(prompt=closed.MULTI_PROMPT[lang].format(text=msg), reference=label, case_ref={"label": label},
                 response=wrong or label, defect="wrong_label" if wrong else "")
        out.append(r)
    return out


def _perturb(expected: dict, kind: str, lang: str) -> str:
    e = copy.deepcopy(expected)
    if kind == "wrong_amount":
        e["amount"] = e["amount"] * 10 if e["amount"] < 1000 else e["amount"] + 1000
    elif kind == "wrong_date":
        y, m, d = e["date"].split("-")
        e["date"] = f"{y}-{d}-{m}" if int(d) <= 12 and d != m else f"{y}-{m}-{int(d) % 28 + 1:02d}"
    elif kind == "missing_field":
        del e["currency"]
    elif kind == "wrong_category":
        e["category"] = "office" if e["category"] != "office" else "hardware"
    elif kind == "not_json":
        return (f"供應商是{e['vendor']}，金額 {e['amount']} {e['currency']}，日期 {e['date']}，類別為 {e['category']}。" if lang == "zh"
                else f"The vendor is {e['vendor']}, the amount is {e['amount']} {e['currency']}, dated {e['date']}, category {e['category']}.")
    return dumps(e)


def records_extract() -> list[dict]:
    out = []
    for i, (lang, src, expected) in enumerate(closed.EXTRACT, 1):
        r = base("ext", i, lang, "extraction.structured")
        kind = closed.EXTRACT_BAD.get(i, "")
        r.update(prompt=closed.EXTRACT_PROMPT[lang].format(text=src), reference=dumps(expected), case_ref={"json": expected},
                 response=_perturb(expected, kind, lang) if kind else dumps(expected), defect=kind)
        out.append(r)
    return out


def records_qa_closed() -> list[dict]:
    out = []
    for i, (lang, q, answer, required, response, defect) in enumerate(qa.QA_CLOSED, 1):
        r = base("qc", i, lang, "qa.closed")
        r.update(prompt=qa.QA_CLOSED_PROMPT[lang].format(q=q), reference=answer, case_ref={"answer": answer, "required": required}, response=response, defect=defect)
        out.append(r)
    return out


def records_qa_open() -> list[dict]:
    out = []
    for i, (lang, q, answer, facts, response, defect) in enumerate(qa.QA_OPEN, 1):
        r = base("qo", i, lang, "qa.open")
        r.update(prompt=qa.QA_OPEN_PROMPT[lang].format(q=q), reference=answer, case_ref={"answer": answer, "facts": facts}, response=response, defect=defect)
        out.append(r)
    return out


def records_translation() -> list[dict]:
    out = []
    for i, (lang, src, ref, response, defect) in enumerate(text.TRANSLATION, 1):
        r = base("tr", i, lang, "translation")
        r.update(prompt=text.TRANSLATION_PROMPT[lang].format(source=src), reference=ref, case_ref={"answer": ref}, response=response, defect=defect,
                 context_source=src, vars={"source": src, "target_lang": "zh-TW" if lang == "zh" else "en"})
        out.append(r)
    return out


def records_summary() -> list[dict]:
    out = []
    for i, (lang, src, ref, facts, response, defect) in enumerate(text.SUMMARY, 1):
        r = base("sum", i, lang, "summarization")
        r.update(prompt=text.SUMMARY_PROMPT[lang].format(source=src), reference=ref, case_ref={"answer": ref, "facts": facts}, response=response, defect=defect,
                 context_source=src, vars={"source": src})
        out.append(r)
    return out


def records_generation() -> list[dict]:
    out = []
    for i, (lang, instruction, points, ref, response, defect) in enumerate(text.GENERATION, 1):
        r = base("gen", i, lang, "generation.open")
        rubric = ("必須符合：" + "；".join(points)) if lang == "zh" else ("Must satisfy: " + "; ".join(points))
        r.update(prompt=text.GENERATION_PROMPT[lang].format(instruction=instruction), reference=ref, case_ref={"answer": ref, "facts": points},
                 rubric=rubric, response=response, defect=defect)
        out.append(r)
    return out


def _doc(doc_id: str) -> dict:
    _, title, body = systems.KB[doc_id]
    return {"doc_id": doc_id, "title": title, "text": f"{title}：{body}" if systems.KB[doc_id][0] == "zh" else f"{title}: {body}"}


def records_rag() -> list[dict]:
    out = []
    for i, (lang, q, answer, required, gold, retrieved, response, defect) in enumerate(systems.RAG, 1):
        r = base("rag", i, lang, "qa.closed", "rag")
        ref = answer or systems.NO_ANSWER[lang]
        r.update(prompt=q, system=systems.RAG_SYSTEM[lang], reference=ref, response=response, defect=defect,
                 case_ref={"answer": ref, "required": required, "gold_doc_ids": gold, "answerable": answer is not None},
                 contexts=[_doc(d) for d in retrieved], gold=[_doc(d) for d in gold])
        out.append(r)
    return out


def records_agent() -> list[dict]:
    out = []
    for i, (lang, request, calls, ref, required, response, defect, actual) in enumerate(systems.AGENT, 1):
        r = base("ag", i, lang, "qa.closed", "agent")
        expected = [{"name": n, "args": a} for n, a, _ in calls]
        made = calls if actual is None else actual
        r.update(prompt=request, system=systems.AGENT_SYSTEM[lang], reference=ref, response=response, defect=defect,
                 case_ref={"answer": ref, "required": required, "expected_tool_calls": expected,
                           "assertions": [("最終回覆應包含：" if lang == "zh" else "The final reply must mention: ") + "、".join(x if isinstance(x, str) else x[0] for x in required)]},
                 expected_calls=expected, calls=[{"name": n, "args": a, "result": res} for n, a, res in made])
        out.append(r)
    return out


DATASETS = [
    ("01-classification-binary", "Binary classification: does a customer message need a human?", records_binary),
    ("02-classification-multiclass", "Multiclass classification: route an internal request to one of six teams", records_multi),
    ("03-extraction-structured", "Structured extraction: expense text to a JSON object", records_extract),
    ("04-qa-closed", "Closed question answering: short factual answers about IT basics", records_qa_closed),
    ("05-qa-open", "Open question answering: two- or three-sentence explanations", records_qa_open),
    ("06-translation", "Translation: English to Traditional Chinese (20) and Traditional Chinese to English (10)", records_translation),
    ("07-summarization", "Summarization: one-sentence summaries of workplace notices and reports", records_summary),
    ("08-generation-open", "Open generation: short workplace writing with stated constraints", records_generation),
    ("09-rag", "RAG: questions over a 12-document company handbook, four of them unanswerable", records_rag),
    ("10-agent", "Agent: an IT service desk assistant with six tools", records_agent),
]

TASKSPEC_METRICS = {
    "01-classification-binary": "positive_label: \"yes\"\nmetrics:\n  - name: regex_extract_match\n    params: {pattern: '(?i)\\b(yes|no)\\b', field: label, which: last}\n",
    "02-classification-multiclass": "metrics:\n  - {name: label_match}\n",
    "03-extraction-structured": "metrics:\n  - {name: json_valid}\n  - {name: json_field_f1, threshold: 1.0}\n",
    "04-qa-closed": "metrics:\n  - {name: contains_required}\n",
    # 05 to 08 are judged tasks: the overlap scores below are for orientation only and do not decide pass or fail
    "05-qa-open": "metrics:\n  - {name: rouge_l}\n",
    "06-translation": "metrics:\n  - {name: chrf}\n  - {name: script_check}\n",
    "07-summarization": "metrics:\n  - {name: rouge_l}\n",
    "08-generation-open": "metrics:\n  - {name: length_limit}\n",
    "09-rag": "metrics:\n  - {name: contains_required}\n  - {name: hit_at_k, params: {k: 2}}\n  - {name: refusal_correct}\n",
    "10-agent": "metrics:\n  - {name: contains_required}\n  - {name: tool_selection}\n  - {name: tool_args_match}\n  - {name: trajectory_in_order}\n  - {name: trajectory_exact}\n",
}


# ---------- the common format ---------------------------------------------------------------------------------

def case_of(r: dict) -> dict:
    c = {"id": r["id"], "scenario": r["scenario"], "task": r["task"], "input": r["prompt"]}
    if r.get("vars"):
        c["vars"] = r["vars"]
    c["reference"] = r["case_ref"]
    if r["rubric"]:
        c["rubric"] = r["rubric"]
    c["tags"] = {"lang": r["lang"]}
    return c


def run_of(r: dict, response: str | None = None, system: str = CONTROLLED) -> dict:
    run = {"case_id": r["id"], "run_id": system, "system": system, "output": r["response"] if response is None else response}
    if r["contexts"]:
        run["retrieved"] = [{"doc_id": d["doc_id"], "text": d["text"]} for d in r["contexts"]]
    if r["scenario"] == "agent":
        run["tool_calls"] = r["calls"]
    return run


def taskspec(name: str, title: str, r0: dict) -> str:
    sut = ("sut:\n  mode: precomputed            # a plain model endpoint cannot retrieve or call tools: bring runs from your own system\n  runs: runs.controlled.jsonl\n"
           if r0["scenario"] != "model" else
           "sut:\n  mode: generate\n  endpoint: mock               # pass --endpoint NAME for a real model, or --runs runs.controlled.jsonl to score the controlled responses\n  prompt: \"{input}\"\n")
    metrics = TASKSPEC_METRICS.get(name, "# metrics omitted: the defaults for this task apply\n")
    head = f"id: csp-baseline-{name}\ntitle: \"{title}\"\ntask: {r0['task']}\nscenario: {r0['scenario']}\ndataset: cases.jsonl\nowner: evaluation-baseline\n\n"
    return head + sut + "\n" + metrics


# ---------- Amazon Bedrock ----------------------------------------------------------------------------------------

def aws_model(r: dict, response: str | None, ident: str) -> dict:
    row = {"prompt": r["prompt"], "referenceResponse": r["reference"], "category": r["lang"]}
    if response is not None:
        row["modelResponses"] = [{"response": response, "modelIdentifier": ident}]
    return row


def _content(s: str) -> dict:
    return {"content": [{"text": s}]}


def aws_rag(r: dict, response: str | None, ident: str) -> dict:
    turn: dict = {"prompt": _content(r["prompt"]), "referenceResponses": [_content(r["reference"])]}
    if response is not None:
        if r["gold"]:
            turn["referenceContexts"] = [_content(d["text"]) for d in r["gold"]]
        turn["output"] = {"text": response, "modelIdentifier": ident, "knowledgeBaseIdentifier": KB_ID,
                          "retrievedPassages": {"retrievalResults": [{"name": d["doc_id"], "content": {"text": d["text"]}} for d in r["contexts"]]}}
    return {"conversationTurns": [turn]}


def aws_agentcore(rs: list[dict]) -> dict:
    return {"scenarios": [{"scenario_id": r["id"], "turns": [{"input": r["prompt"], "expected_response": r["reference"]}],
                           "expected_trajectory": [c["name"] for c in r["expected_calls"]], "assertions": r["case_ref"]["assertions"],
                           "metadata": {"lang": r["lang"]}} for r in rs]}


# ---------- Microsoft Foundry ------------------------------------------------------------------------------------

def azure_model(r: dict, response: str | None) -> dict:
    row = {"id": r["id"], "category": r["lang"], "query": r["prompt"]}
    if response is not None:
        row["response"] = response
        ctx = "\n\n".join(d["text"] for d in r["contexts"]) or r["context_source"]
        if ctx:
            row["context"] = ctx
    row["ground_truth"] = r["reference"]
    return row


def _azure_query(r: dict) -> list[dict]:
    return [{"role": "system", "content": r["system"]}, {"role": "user", "content": r["prompt"]}]


def azure_agent(r: dict, response: str | None) -> dict:
    row = {"id": r["id"], "category": r["lang"], "query": _azure_query(r)}
    if response is not None:
        msgs, actions, tool_calls = [], [], []
        for n, c in enumerate(r["calls"], 1):
            call = {"type": "tool_call", "tool_call_id": f"call_{n}", "name": c["name"], "arguments": c["args"]}
            msgs.append({"role": "assistant", "content": [call]})
            msgs.append({"role": "tool", "tool_call_id": call["tool_call_id"], "content": [{"type": "tool_result", "tool_result": c["result"]}]})
            actions.append({"role": "assistant", "content": [call]})      # the shape of the SDK's task-navigation-efficiency sample
            tool_calls.append(call)
        msgs.append({"role": "assistant", "content": response})
        row.update(response=msgs, tool_calls=tool_calls, actions=actions)
    row.update(ground_truth=r["reference"], tool_definitions=[{"type": "function", **t} for t in systems.TOOLS],
               expected_actions=[c["name"] for c in r["expected_calls"]])
    return row


# ---------- Google Cloud (Gen AI evaluation service) --------------------------------------------------

def gcp_model(r: dict, response: str | None) -> dict:
    row = {"prompt": r["prompt"]}
    if response is not None:
        row["response"] = response
    row["reference"] = r["reference"]
    return row


def gcp_rag(r: dict, response: str | None) -> dict:
    if response is None:
        return {"prompt": r["prompt"], "reference": r["reference"]}
    ctx = "\n\n".join(f"[{d['doc_id']}] {d['text']}" for d in r["contexts"])
    label = ("文件：", "問題：") if r["lang"] == "zh-TW" else ("Documents:", "Question:")
    return {"prompt": f"{r['system']}\n\n{label[0]}\n{ctx}\n\n{label[1]}{' ' if r['lang'] == 'en' else ''}{r['prompt']}", "response": response,
            "reference": r["reference"], "context": ctx, "question": r["prompt"]}


def _trajectory(calls: list[dict]) -> list[dict]:
    return [{"tool_name": c["name"], "tool_input": c["args"]} for c in calls]


def gcp_agent(r: dict, response: str | None) -> dict:
    row = {"prompt": r["prompt"]}
    if response is not None:
        events = []
        for c in r["calls"]:
            events.append({"content": {"role": "model", "parts": [{"function_call": {"name": c["name"], "args": c["args"]}}]}})
            events.append({"content": {"role": "user", "parts": [{"function_response": {"name": c["name"], "response": c["result"]}}]}})
        row.update(response=response, intermediate_events=events, predicted_trajectory=_trajectory(r["calls"]))
    row.update(reference=r["reference"], reference_trajectory=_trajectory(r["expected_calls"]))
    return row


# ---------- writing ---------------------------------------------------------------------------------------------------

def cloud_files(d: Path, rs: list[dict], responses: dict[str, str] | None, ident: str, suffix: str) -> None:
    """responses=None writes the prompt-and-answer files; otherwise the files that carry responses."""
    scenario = rs[0]["scenario"]
    resp = (lambda r: responses[r["id"]]) if responses is not None else (lambda r: None)
    name = "prompts.jsonl" if responses is None else f"byoi{suffix}.jsonl"
    if scenario == "model":
        write_jsonl(d / "aws" / name, [aws_model(r, resp(r), ident) for r in rs])
        write_jsonl(d / "azure" / name, [azure_model(r, resp(r)) for r in rs])
        write_jsonl(d / "gcp" / name, [gcp_model(r, resp(r)) for r in rs])
    elif scenario == "rag":
        write_jsonl(d / "aws" / name, [aws_rag(r, resp(r), ident) for r in rs])
        write_jsonl(d / "azure" / name, [azure_model(r, resp(r)) for r in rs])
        write_jsonl(d / "gcp" / name, [gcp_rag(r, resp(r)) for r in rs])
    else:
        if responses is None:
            (d / "aws").mkdir(parents=True, exist_ok=True)
            (d / "aws" / "agentcore_dataset.json").write_text(json.dumps(aws_agentcore(rs), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        else:       # final answers in Bedrock model-evaluation format; the tool calls are in byoi_sessions.jsonl (AgentCore Evaluations)
            write_jsonl(d / "aws" / f"final_answer_byoi{suffix}.jsonl", [aws_model(r, resp(r), ident) for r in rs])
        write_jsonl(d / "azure" / name, [azure_agent(r, resp(r)) for r in rs])
        write_jsonl(d / "gcp" / name, [gcp_agent(r, resp(r)) for r in rs])


def build_all() -> None:
    out = HERE / "datasets"
    sessions = out / "10-agent" / "aws" / "byoi_sessions.jsonl"        # written by tools/make_agentcore_sessions.py
    kept = sessions.read_bytes() if sessions.exists() else None
    if out.exists():
        shutil.rmtree(out)
    for name, title, make in DATASETS:
        rs, d = make(), out / name
        assert len(rs) == 30 and [r["lang"] for r in rs] == ["zh-TW"] * 20 + ["en"] * 10, name
        write_jsonl(d / "cases.jsonl", [case_of(r) for r in rs])
        write_jsonl(d / "runs.controlled.jsonl", [run_of(r) for r in rs])
        write_jsonl(d / "answer_key.jsonl", [{"id": r["id"], "line": n, "lang": r["lang"], "expected_verdict": "fail" if r["defect"] else "pass",
                                               "defect": r["defect"] or None} for n, r in enumerate(rs, 1)])
        (d / "taskspec.yaml").write_text(taskspec(name, title, rs[0]), encoding="utf-8")
        cloud_files(d, rs, None, CONTROLLED, "")
        cloud_files(d, rs, {r["id"]: r["response"] for r in rs}, CONTROLLED, "")
        bad = sum(bool(r["defect"]) for r in rs)
        print(f"{name:30} 30 cases, {bad} controlled responses with a defect")
    if kept is not None:
        sessions.write_bytes(kept)
    kb = HERE / "kb"
    if kb.exists():
        shutil.rmtree(kb)
    kb.mkdir()
    for doc_id, (_, title, body) in systems.KB.items():
        (kb / f"{doc_id}.md").write_text(f"# {title}\n\n{body}\n", encoding="utf-8")
    (HERE / "tools.json").write_text(json.dumps(systems.TOOLS, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    agent = {"agent_id": "it_service_desk", "agent_type": "LlmAgent", "description": "IT service desk assistant",
             "instruction": systems.AGENT_SYSTEM["en"], "tools": [{"function_declarations": systems.TOOLS}]}
    (HERE / "gcp_agent_info.json").write_text(json.dumps({"name": "it_service_desk", "root_agent_id": "it_service_desk", "agents": {"it_service_desk": agent}},
                                                         ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def add_real_runs(dataset: str, runs_path: str, ident: str) -> None:
    """Write byoi.<ident>.jsonl in each cloud folder from a runs.jsonl produced by `aief run` (model tasks only)."""
    make = {n: m for n, _, m in DATASETS}[dataset]
    rs = make()
    if rs[0]["scenario"] != "model":
        raise SystemExit("--runs is for the eight model tasks; for RAG and agent, edit runs.controlled.jsonl in the same shape and extend build.py")
    outputs: dict[str, str] = {}
    for line in Path(runs_path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            run = json.loads(line)
            outputs.setdefault(run["case_id"], run.get("output") or "")
    missing = [r["id"] for r in rs if r["id"] not in outputs]
    if missing:
        raise SystemExit(f"{runs_path} has no run for: {', '.join(missing)}")
    empty = [i for i, o in outputs.items() if not o.strip()]
    if empty:
        raise SystemExit(f"{runs_path} has an empty output for: {', '.join(empty)} (did the run fail? check the `error` field)")
    cloud_files(HERE / "datasets" / dataset, rs, outputs, ident, f".{ident}")
    print(f"wrote byoi.{ident}.jsonl under {dataset}/aws, azure and gcp")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--runs", help="runs.jsonl from `aief run`, to export real model outputs in the three cloud formats")
    p.add_argument("--dataset", help="dataset folder name, e.g. 05-qa-open (with --runs)")
    p.add_argument("--name", default="model", help="identifier for the model that produced --runs")
    a = p.parse_args()
    if a.runs:
        if not a.dataset:
            p.error("--runs needs --dataset")
        add_real_runs(a.dataset, a.runs, a.name)
    else:
        build_all()
