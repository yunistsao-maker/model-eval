"""Raw data in, draft cases out.

    inbox/<usecase>/*.csv|tsv|jsonl|json|xlsx|txt|md   ->   usecases/<usecase>/cases.draft.jsonl

A dataset is only *golden* once a person has checked it. So ingestion never writes cases.jsonl:
it writes drafts, each marked with where it came from and how it was made, and `aief approve`
promotes the ones a named reviewer accepts.

Two ways a draft is made:
- rule:  a table that already holds the expectation (label, answer, translation, JSON...). Columns are
         mapped to case fields by header name. Deterministic, no model call.
- llm:   documents, or a table with inputs only. A model drafts the question/answer, and must quote
         its evidence; a draft whose evidence is not found verbatim in the source is dropped.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .metrics.deterministic import extract_json
from .metrics.text import normalize
from .providers import EndpointConfig, get_provider
from .schema import read_jsonl, validate_cases, write_jsonl
from .spec import scaffold

TABLE_EXT = {".csv", ".tsv", ".jsonl", ".json", ".xlsx"}
DOC_EXT = {".txt", ".md"}

# Header names (lower-cased) that map to a case field. First match wins, in this order.
ALIASES: dict[str, list[str]] = {
    "id": ["id", "case_id", "編號"],
    "source": ["source", "source_text", "original", "原文"],
    "target": ["target", "translation", "譯文", "翻譯"],
    "summary": ["summary", "摘要"],
    "json": ["json", "expected_json", "fields", "預期欄位"],
    "labels": ["labels", "標籤集"],
    "label": ["label", "class", "category", "intent", "標籤", "類別", "分類", "意圖"],
    "answer": ["answer", "expected", "expected_answer", "reference", "ground_truth", "答案", "參考答案", "標準答案", "預期答案", "回覆"],
    "input": ["input", "question", "query", "prompt", "text", "message", "問題", "提問", "輸入", "訊息", "內容", "工單"],
    "required": ["required", "must_include", "keywords", "關鍵字", "必要字串"],
    "gold_doc_ids": ["gold_doc_ids", "doc_ids", "doc_id", "文件編號"],
    "rubric": ["rubric", "criteria", "評分標準"],
    "target_lang": ["target_lang", "目標語言"],
}
TAG_COLUMNS = {"lang", "language", "語言", "difficulty", "難度", "topic", "主題", "product", "產品"}

# Patterns that suggest personal or secret data. Flagged drafts cannot be approved without --allow-flagged.
SENSITIVE = {
    "email": re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"),
    "phone": re.compile(r"(?<!\d)(?:\+?886[-\s]?|0)9\d{2}[-\s]?\d{3}[-\s]?\d{3}(?!\d)"),
    "tw_national_id": re.compile(r"(?<![A-Za-z0-9])[A-Z][12]\d{8}(?!\d)"),
    "card_number": re.compile(r"(?<!\d)(?:\d[ -]?){13,16}(?!\d)"),
    "secret_key": re.compile(r"\b(?:sk-[A-Za-z0-9_-]{16,}|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{20,})\b"),
}


@dataclass
class IngestReport:
    usecase: str
    task: str | None = None
    files: list[str] = field(default_factory=list)
    mapping: dict[str, dict[str, str]] = field(default_factory=dict)     # file -> {case field: column}
    new: int = 0
    kept_draft: int = 0            # already drafted earlier; the existing (possibly hand-edited) draft is kept
    already_approved: int = 0
    duplicates: int = 0
    dropped: list[str] = field(default_factory=list)                     # reason per dropped row or draft
    flagged: dict[str, list[str]] = field(default_factory=dict)          # case id -> flags
    problems: list[dict[str, Any]] = field(default_factory=list)         # validation problems in the drafts
    notes: list[str] = field(default_factory=list)

    def markdown(self) -> str:
        lines = [f"# Ingest report: {self.usecase}", "",
                 f"Task `{self.task}`. Files: {', '.join(self.files) or 'none'}.", "",
                 "| New drafts | Kept earlier drafts | Already approved | Duplicates | Dropped | Flagged |", "| --- | --- | --- | --- | --- | --- |",
                 f"| {self.new} | {self.kept_draft} | {self.already_approved} | {self.duplicates} | {len(self.dropped)} | {len(self.flagged)} |", ""]
        for f, m in self.mapping.items():
            lines += [f"Column mapping for `{f}`: " + ", ".join(f"`{col}` -> {fld}" for fld, col in m.items()), ""]
        for title, items in (("Notes", self.notes), ("Dropped", self.dropped[:50]),
                             ("Flagged for sensitive-looking content", [f"`{k}`: {', '.join(v)}" for k, v in self.flagged.items()]),
                             ("Validation problems", [f"`{p['case']}`: {p['msg']}" for p in self.problems[:50]])):
            if items:
                lines += [f"## {title}", ""] + [f"- {i}" for i in items] + [""]
        lines += ["## Next", "", "1. Open `cases.draft.jsonl`, correct or delete drafts. Every draft is unverified until a person has read it.",
                  f"2. `aief approve usecases/{self.usecase} --all --reviewer YOUR-NAME` (or `--ids a,b`).",
                  f"3. `aief validate usecases/{self.usecase}/taskspec.yaml`, then `aief run usecases/{self.usecase}/taskspec.yaml`.", ""]
        return "\n".join(lines)


# ---------- reading raw files ---------------------------------------------------

def read_table(path: Path) -> list[dict[str, Any]]:
    ext = path.suffix.lower()
    if ext in (".csv", ".tsv"):
        text = path.read_text(encoding="utf-8-sig")
        delim = "\t" if ext == ".tsv" else ","
        if ext == ".csv" and text.strip():
            try:
                delim = csv.Sniffer().sniff(text[:4000], delimiters=",;\t|").delimiter
            except csv.Error:            # a single-column file has no delimiter to find
                delim = ","
        return [dict(r) for r in csv.DictReader(text.splitlines(), delimiter=delim)]
    if ext == ".jsonl":
        return read_jsonl(path)
    if ext == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        rows = data if isinstance(data, list) else next((v for v in data.values() if isinstance(v, list)), [])
        return [r for r in rows if isinstance(r, dict)]
    if ext == ".xlsx":
        try:
            import openpyxl
        except ImportError as e:
            raise RuntimeError("reading .xlsx needs openpyxl: pip install openpyxl") from e
        ws = openpyxl.load_workbook(path, read_only=True, data_only=True).active
        it = ws.iter_rows(values_only=True)
        header = [str(h).strip() if h is not None else "" for h in next(it, [])]
        return [{h: v for h, v in zip(header, row) if h} for row in it if any(c not in (None, "") for c in row)]
    raise ValueError(f"unsupported table type {ext}")


def map_columns(columns: list[str], override: dict[str, str] | None = None) -> dict[str, str]:
    """{case field: column name}. `override` comes from ingest.yaml and wins over header matching."""
    lower = {str(c).strip().lower(): c for c in columns}
    out: dict[str, str] = {}
    for fld, col in (override or {}).items():
        if col not in columns:
            raise ValueError(f"ingest.yaml maps {fld} to column '{col}', which is not in the file ({', '.join(map(str, columns))})")
        out[fld] = col
    used = set(out.values())
    for fld, names in ALIASES.items():
        if fld in out:
            continue
        hit = next((lower[n] for n in names if n in lower and lower[n] not in used), None)
        if hit is not None:
            out[fld] = hit
            used.add(hit)
    return out


def infer_task(m: dict[str, str], rows: list[dict[str, Any]]) -> str | None:
    """Pick the task category from which expectation columns exist. None = no expectation to learn from."""
    val = lambda fld: [str(r.get(m[fld]) or "").strip() for r in rows if str(r.get(m[fld]) or "").strip()] if fld in m else []
    if "source" in m and "target" in m:
        return "translation"
    if "summary" in m and ("source" in m or "input" in m):
        return "summarization"
    if "json" in m:
        return "extraction.structured"
    if "labels" in m:
        return "classification.multilabel"
    if "label" in m:
        return "classification.binary" if len({normalize(v) for v in val("label")}) <= 2 else "classification.multiclass"
    if "answer" in m and "input" in m:
        answers = sorted(len(a) for a in val("answer"))
        return "qa.closed" if answers and answers[len(answers) // 2] <= 40 else "qa.open"
    return None


def _cell(row: dict[str, Any], m: dict[str, str], fld: str) -> str:
    v = row.get(m[fld]) if fld in m else None
    return "" if v is None else str(v).strip()


def _split(s: str) -> list[str]:
    return [x.strip() for x in re.split(r"[,，、;；|\n]+", s) if x.strip()]


def row_to_case(row: dict[str, Any], m: dict[str, str], task: str, usecase: str, target_lang: str | None = None) -> tuple[dict[str, Any] | None, str]:
    """Build one case dict from a table row. Returns (case, '') or (None, reason it was dropped)."""
    g = lambda fld: _cell(row, m, fld)
    case: dict[str, Any] = {}
    ref: dict[str, Any] = {}
    if task == "translation":
        if not g("source") or not g("target"):
            return None, "empty source or target"
        case["vars"] = {"source": g("source"), "target_lang": g("target_lang") or target_lang or "zh-TW"}
        ref["answer"] = g("target")
    elif task == "summarization":
        src = g("source") or g("input")
        if not src or not g("summary"):
            return None, "empty source or summary"
        case["vars"] = {"source": src}
        ref["answer"] = g("summary")
    else:
        if not g("input"):
            return None, "empty input"
        case["input"] = g("input")
        if task == "extraction.structured":
            raw = row.get(m["json"])
            try:
                ref["json"] = raw if isinstance(raw, dict) else extract_json(str(raw))
            except ValueError:
                return None, "json column is not valid JSON"
            if not isinstance(ref["json"], dict):
                return None, "json column is not an object"
        elif task == "classification.multilabel":
            ref["labels"] = _split(g("labels"))
            if not ref["labels"]:
                return None, "empty labels"
        elif task.startswith("classification"):
            if not g("label"):
                return None, "empty label"
            ref["label"] = g("label")
        else:
            if not g("answer"):
                return None, "empty answer"
            ref["answer"] = g("answer")
            if task == "qa.open":
                ref["facts"] = [g("answer")]
    if g("required"):
        ref["required"] = _split(g("required"))
    if g("gold_doc_ids"):
        ref["gold_doc_ids"] = _split(g("gold_doc_ids"))
    if g("rubric"):
        case["rubric"] = g("rubric")
    tags = {str(c).strip().lower(): str(v).strip() for c, v in row.items()
            if (str(c).strip().lower() in TAG_COLUMNS or str(c).lower().startswith("tag_")) and v not in (None, "")}
    key = g("id") or _stable_id(usecase, case.get("input") or case["vars"]["source"])
    out = {"id": key, **case, "reference": ref}
    if tags:
        out["tags"] = tags
    return out, ""


def _stable_id(usecase: str, text: str) -> str:
    """Same text -> same id, so ingesting a file twice never creates a second copy."""
    return f"{re.sub(r'[^a-z0-9]+', '-', usecase.lower()).strip('-')[:16]}-{hashlib.sha1(normalize(text).encode('utf-8')).hexdigest()[:8]}"


def sensitive_flags(case: dict[str, Any]) -> list[str]:
    blob = json.dumps(case, ensure_ascii=False)
    return [name for name, rx in SENSITIVE.items() if rx.search(blob)]


# ---------- documents and model-drafted cases -----------------------------------

def chunk_document(path: Path, max_chars: int = 900) -> list[dict[str, str]]:
    """Split a text or Markdown file into passages at blank lines and headings, merged up to max_chars."""
    parts = [p.strip() for p in re.split(r"\n\s*\n|(?=^#{1,6} )", path.read_text(encoding="utf-8-sig"), flags=re.M) if p.strip()]
    chunks: list[str] = []
    for p in parts:
        if chunks and len(chunks[-1]) + len(p) + 2 <= max_chars and not p.startswith("#"):
            chunks[-1] += "\n\n" + p
        else:
            chunks.append(p)
    stem = re.sub(r"[^A-Za-z0-9_-]+", "-", path.stem).strip("-") or "doc"
    kept = [c for c in chunks if len(c) >= 20]            # a lone title is not a passage
    return [{"doc_id": f"{stem}-{i:03d}", "text": c, "source_file": path.name} for i, c in enumerate(kept, 1)]


DRAFT_QA_PROMPT = """You are helping build an evaluation dataset. From the passage below, write up to {k} question and answer pairs.

Rules:
- Each question must be answerable from this passage alone, and must make sense without seeing it.
- The answer is short and exact (a number, a name, a duration, a short phrase), in the passage's language.
- "evidence" is the sentence from the passage that contains the answer, copied character for character.
- "key" is the few characters of the answer that a correct reply cannot omit, copied from the passage.
- Write in the same language as the passage. Do not invent anything the passage does not state.

Return only a JSON array: [{{"question": "...", "answer": "...", "evidence": "...", "key": "..."}}]

[Passage {doc_id}]
{text}"""

DRAFT_ANSWER_PROMPT = """You are helping build an evaluation dataset. Draft a reference answer for the input below.
A human expert will correct it before it is used, so be concise and state only what you are sure of.
If you cannot answer reliably, return an empty answer.

Return only JSON: {{"answer": "...", "key": "<the few characters a correct answer cannot omit, or empty>"}}

[Input]
{input}"""


def draft_from_passage(chunk: dict[str, str], endpoint: EndpointConfig, usecase: str, k: int = 2) -> tuple[list[dict[str, Any]], list[str]]:
    """Ask the model for QA pairs, then keep only those whose evidence is really in the passage."""
    resp = get_provider(endpoint).generate(DRAFT_QA_PROMPT.format(k=k, doc_id=chunk["doc_id"], text=chunk["text"]),
                                           role="draft", chunk=chunk, k=k)
    try:
        items = extract_json(resp.text)
    except ValueError:
        return [], [f"{chunk['doc_id']}: model output was not JSON"]
    cases, dropped = [], []
    squash = lambda s: "".join(str(s).split())
    for it in items if isinstance(items, list) else []:
        q, a, ev = (str(it.get(x) or "").strip() for x in ("question", "answer", "evidence"))
        if not q or not a:
            dropped.append(f"{chunk['doc_id']}: draft without question or answer")
        elif not ev or squash(ev) not in squash(chunk["text"]):
            dropped.append(f"{chunk['doc_id']}: evidence not found verbatim in the passage, draft discarded ({q[:40]})")
        else:
            key = str(it.get("key") or "").strip()
            ref: dict[str, Any] = {"answer": a, "gold_doc_ids": [chunk["doc_id"]], "answerable": True}
            if key and squash(key) in squash(chunk["text"]) and squash(key) in squash(a):
                ref["required"] = [key]
            cases.append({"id": _stable_id(usecase, q), "scenario": "rag", "input": q, "reference": ref,
                          "meta": {"evidence": ev, "source_file": chunk["source_file"]}})
    return cases, dropped


def draft_answer(text: str, endpoint: EndpointConfig, usecase: str) -> dict[str, Any] | None:
    resp = get_provider(endpoint).generate(DRAFT_ANSWER_PROMPT.format(input=text), role="draft_answer", input=text)
    try:
        it = extract_json(resp.text)
    except ValueError:
        return None
    a = str((it or {}).get("answer") or "").strip() if isinstance(it, dict) else ""
    if not a:
        return None
    ref: dict[str, Any] = {"answer": a, "facts": [a]}
    key = str(it.get("key") or "").strip()
    if key and normalize(key) in normalize(a):
        ref["required"] = [key]
    return {"id": _stable_id(usecase, text), "input": text, "reference": ref}


# ---------- one use case ----------------------------------------------------------

def ingest_usecase(usecase: str, files: list[Path], out_root: Path, task: str | None = None, endpoint: EndpointConfig | None = None,
                   columns: dict[str, str] | None = None, target_lang: str | None = None, per_passage: int = 2,
                   max_cases: int = 200, refresh: bool = False) -> IngestReport:
    rep = IngestReport(usecase=usecase, task=task)
    out_dir = out_root / usecase
    approved_path, draft_path = out_dir / "cases.jsonl", out_dir / "cases.draft.jsonl"
    approved = {c["id"] for c in read_jsonl(approved_path)} if approved_path.exists() else set()
    old_drafts = {c["id"]: c for c in read_jsonl(draft_path)} if draft_path.exists() else {}
    made: dict[str, dict[str, Any]] = {}
    seen: set[str] = set()
    docs: list[dict[str, str]] = []
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    def add(case: dict[str, Any], how: str, source: str) -> None:
        if len(made) >= max_cases:
            return
        if case["id"] in seen:
            rep.duplicates += 1
            return
        seen.add(case["id"])
        if case["id"] in approved:
            rep.already_approved += 1
            return
        case.setdefault("meta", {}).update(status="draft", generated_by=how, source_file=source, ingested_at=now)
        flags = sensitive_flags(case)
        if flags:
            case["meta"]["flags"] = flags
            rep.flagged[case["id"]] = flags
        if case["id"] in old_drafts and not refresh:
            made[case["id"]] = old_drafts[case["id"]]
            rep.kept_draft += 1
        else:
            made[case["id"]] = case
            rep.new += 1

    for path in sorted(files):
        ext = path.suffix.lower()
        rep.files.append(path.name)
        if ext in TABLE_EXT:
            rows = read_table(path)
            if not rows:
                rep.notes.append(f"`{path.name}` has no rows")
                continue
            m = map_columns(list(rows[0].keys()), columns)
            rep.mapping[path.name] = m
            t = task or rep.task or infer_task(m, rows)
            if t is None:
                if "input" not in m:
                    rep.notes.append(f"`{path.name}`: no input column recognised (columns: {', '.join(map(str, rows[0].keys()))}). Rename a header or add `columns:` to ingest.yaml.")
                elif endpoint is None:
                    rep.notes.append(f"`{path.name}` has inputs but no expected answer, label or translation. A golden case needs an expectation: "
                                     "add that column, or pass --endpoint to let a model draft reference answers for a reviewer to correct.")
                else:
                    rep.task = rep.task or "qa.open"
                    for i, row in enumerate(rows, 2):
                        text = _cell(row, m, "input")
                        c = draft_answer(text, endpoint, usecase) if text else None
                        if c:
                            add(c, f"llm:{endpoint.name}", path.name)
                        else:
                            rep.dropped.append(f"{path.name} row {i}: no usable draft answer")
                continue
            rep.task = rep.task or t
            for i, row in enumerate(rows, 2):
                c, why = row_to_case(row, m, t, usecase, target_lang)
                if c:
                    add(c, "rule", f"{path.name}:{i}")
                else:
                    rep.dropped.append(f"{path.name} row {i}: {why}")
        elif ext in DOC_EXT:
            chunks = chunk_document(path)
            docs += chunks
            if endpoint is None:
                rep.notes.append(f"`{path.name}` was split into {len(chunks)} passages (docs.jsonl). Questions and answers cannot be derived from a document "
                                 "by rule: pass --endpoint to let a model draft them.")
                continue
            rep.task = rep.task or "qa.closed"
            for ch in chunks:
                cases, dropped = draft_from_passage(ch, endpoint, usecase, per_passage)
                rep.dropped += dropped
                for c in cases:
                    add(c, f"llm:{endpoint.name}", path.name)
        else:
            rep.notes.append(f"`{path.name}` skipped: unsupported type {ext}")

    out_dir.mkdir(parents=True, exist_ok=True)
    carried = {k: v for k, v in old_drafts.items() if k not in made and k not in approved}   # drafts whose raw file is gone stay
    drafts = [*carried.values(), *made.values()]
    if drafts:
        write_jsonl(draft_path, drafts)
        rep.problems = validate_cases(drafts, rep.task) if rep.task else []
    if docs:
        write_jsonl(out_dir / "docs.jsonl", docs)
    if rep.task and not (out_dir / "taskspec.yaml").exists():
        scenario = "rag" if any(c.get("scenario") == "rag" for c in drafts) else "model"
        (out_dir / "taskspec.yaml").write_text(scaffold(usecase, rep.task, scenario)["taskspec.yaml"], encoding="utf-8")
        rep.notes.append("Created `taskspec.yaml` with the default metrics for this task; edit the prompt, endpoint and gates.")
        if scenario == "rag":
            rep.notes.append("These are RAG cases: `aief run` scores your application's answers, so set `sut.mode: http` with your app's URL, "
                             "or export its answers and retrieved passages to `runs.jsonl`. `docs.jsonl` is the corpus to index; its ids are the gold document ids.")
    if len(made) >= max_cases:
        rep.notes.append(f"Stopped at --max-cases {max_cases}.")
    (out_dir / "ingest_report.md").write_text(rep.markdown(), encoding="utf-8")
    return rep


def ingest_inbox(inbox: Path, out_root: Path, endpoints: dict[str, EndpointConfig], endpoint: str | None = None, **opts: Any) -> list[IngestReport]:
    """Every sub-folder of the inbox is one use case. An optional ingest.yaml in it sets task, columns, endpoint, target_lang."""
    reports = []
    for d in sorted(p for p in inbox.iterdir() if p.is_dir()):
        files = [f for f in d.iterdir() if f.is_file() and f.suffix.lower() in TABLE_EXT | DOC_EXT and f.name.lower() != "readme.md"]
        if not files:
            continue
        cfg = yaml.safe_load((d / "ingest.yaml").read_text(encoding="utf-8")) if (d / "ingest.yaml").exists() else {}
        ep_name = endpoint or (cfg or {}).get("endpoint")
        if ep_name and ep_name not in endpoints:
            raise KeyError(f"endpoint '{ep_name}' is not defined in the endpoints file")
        o = {**{k: cfg[k] for k in ("task", "columns", "target_lang") if cfg and k in cfg}, **{k: v for k, v in opts.items() if v is not None}}
        reports.append(ingest_usecase(d.name, files, out_root, endpoint=endpoints[ep_name] if ep_name else None, **o))
    return reports


# ---------- approval: draft -> golden ------------------------------------------------

def approve(usecase_dir: Path, reviewer: str, ids: list[str] | None = None, allow_flagged: bool = False, task: str | None = None) -> dict[str, Any]:
    """Move reviewed drafts into cases.jsonl. Nothing becomes golden without a reviewer's name on it."""
    if not reviewer.strip():
        raise ValueError("--reviewer is required: a golden case records who checked it")
    draft_path, gold_path = usecase_dir / "cases.draft.jsonl", usecase_dir / "cases.jsonl"
    drafts = read_jsonl(draft_path) if draft_path.exists() else []
    gold = read_jsonl(gold_path) if gold_path.exists() else []
    have = {c["id"] for c in gold}
    wanted = set(ids) if ids else None
    unknown = sorted((wanted or set()) - {c["id"] for c in drafts})
    if task is None and (usecase_dir / "taskspec.yaml").exists():
        task = (yaml.safe_load((usecase_dir / "taskspec.yaml").read_text(encoding="utf-8")) or {}).get("task")
    moved, kept, refused = [], [], []
    for c in drafts:
        if wanted is not None and c["id"] not in wanted:
            kept.append(c)
            continue
        flags = (c.get("meta") or {}).get("flags") or sensitive_flags(c)
        problems = validate_cases([c], task)
        if c["id"] in have:
            refused.append({"id": c["id"], "why": "an approved case with this id already exists"})
            kept.append(c)
        elif flags and not allow_flagged:
            refused.append({"id": c["id"], "why": f"looks sensitive ({', '.join(flags)}): remove the data, or pass --allow-flagged after checking"})
            kept.append(c)
        elif problems:
            refused.append({"id": c["id"], "why": problems[0]["msg"]})
            kept.append(c)
        else:
            meta = {k: v for k, v in (c.get("meta") or {}).items() if k != "flags"}
            meta.update(status="approved", reviewed_by=reviewer.strip(), reviewed_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
            moved.append({**c, "meta": meta})
    if moved:
        write_jsonl(gold_path, [*gold, *moved])
        if kept:
            write_jsonl(draft_path, kept)
        else:
            draft_path.unlink()
    return {"approved": len(moved), "remaining_drafts": len(kept), "refused": refused, "unknown_ids": unknown, "golden_total": len(gold) + len(moved)}
