"""Raw data -> draft cases -> approved golden dataset. Offline: the mock endpoint drafts from documents."""
import json
from pathlib import Path

import pytest

from aief.cli import main
from aief.ingest import approve, chunk_document, infer_task, ingest_usecase, map_columns, read_table, sensitive_flags
from aief.providers import load_endpoints
from aief.schema import read_jsonl
from aief.server import bundle
from aief.spec import load_taskspec

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "examples" / "raw"


def test_columns_are_mapped_by_english_and_chinese_headers():
    assert map_columns(["問題", "答案", "必要字串", "難度"]) == {"answer": "答案", "input": "問題", "required": "必要字串"}
    assert map_columns(["text", "label"]) == {"label": "label", "input": "text"}
    assert map_columns(["客戶提問", "標準回覆"], {"input": "客戶提問", "answer": "標準回覆"}) == {"input": "客戶提問", "answer": "標準回覆"}
    with pytest.raises(ValueError):
        map_columns(["a"], {"input": "missing"})


def test_task_is_inferred_from_the_expectation_columns():
    rows = lambda **kw: [dict(zip(kw, vals)) for vals in zip(*kw.values())]
    assert infer_task({"input": "t", "label": "l"}, rows(t=["a", "b", "c"], l=["yes", "no", "Yes"])) == "classification.binary"
    assert infer_task({"input": "t", "label": "l"}, rows(t=["a", "b", "c"], l=["x", "y", "z"])) == "classification.multiclass"
    assert infer_task({"source": "s", "target": "t"}, []) == "translation"
    assert infer_task({"input": "q", "answer": "a"}, rows(q=["q"], a=["30 分鐘"])) == "qa.closed"
    assert infer_task({"input": "q", "answer": "a"}, rows(q=["q"], a=["長" * 80])) == "qa.open"
    assert infer_task({"input": "q"}, rows(q=["q"])) is None            # inputs alone are not an expectation


def test_table_ingest_drafts_dedupes_flags_and_is_idempotent(tmp_path):
    rep = ingest_usecase("my-faq", [RAW / "faq.csv"], tmp_path)
    drafts = read_jsonl(tmp_path / "my-faq" / "cases.draft.jsonl")
    assert (rep.task, rep.new, rep.duplicates, len(rep.dropped)) == ("qa.closed", 5, 1, 1)
    assert not (tmp_path / "my-faq" / "cases.jsonl").exists(), "ingest must never write the golden file"
    assert all(d["meta"]["status"] == "draft" and d["meta"]["generated_by"] == "rule" for d in drafts)
    assert drafts[1]["reference"] == {"answer": "30 分鐘", "required": ["30 分鐘"]} and drafts[1]["meta"]["source_file"] == "faq.csv:3"
    assert list(rep.flagged.values()) == [["email", "phone"]]
    assert load_taskspec(tmp_path / "my-faq" / "taskspec.yaml").task == "qa.closed"

    # a hand edit to a draft survives a second ingest
    drafts[0]["reference"]["answer"] = "EDITED BY A REVIEWER"
    (tmp_path / "my-faq" / "cases.draft.jsonl").write_text("".join(json.dumps(d, ensure_ascii=False) + "\n" for d in drafts), encoding="utf-8")
    again = ingest_usecase("my-faq", [RAW / "faq.csv"], tmp_path)
    assert (again.new, again.kept_draft) == (0, 5)
    assert read_jsonl(tmp_path / "my-faq" / "cases.draft.jsonl")[0]["reference"]["answer"] == "EDITED BY A REVIEWER"


def test_approve_needs_a_reviewer_and_holds_back_flagged_cases(tmp_path):
    ingest_usecase("my-faq", [RAW / "faq.csv"], tmp_path)
    d = tmp_path / "my-faq"
    with pytest.raises(ValueError):
        approve(d, reviewer=" ")
    r = approve(d, reviewer="reviewer-a")
    gold = read_jsonl(d / "cases.jsonl")
    assert (r["approved"], r["remaining_drafts"], len(gold)) == (4, 1, 4) and "sensitive" in r["refused"][0]["why"]
    assert all(c["meta"]["status"] == "approved" and c["meta"]["reviewed_by"] == "reviewer-a" for c in gold)
    # approved cases are never re-drafted or overwritten
    again = ingest_usecase("my-faq", [RAW / "faq.csv"], tmp_path)
    assert (again.new, again.already_approved) == (0, 4) and len(read_jsonl(d / "cases.jsonl")) == 4
    assert approve(d, reviewer="reviewer-a", allow_flagged=True)["golden_total"] == 5 and not (d / "cases.draft.jsonl").exists()
    assert main(["validate", str(d / "taskspec.yaml")]) == 0


def test_documents_need_a_model_and_ungrounded_drafts_are_discarded(tmp_path):
    chunks = chunk_document(RAW / "handbook.md")
    assert [c["doc_id"] for c in chunks][:2] == ["handbook-001", "handbook-002"] and "7 天特休" in chunks[0]["text"] and len(chunks) == 4

    no_model = ingest_usecase("handbook", [RAW / "handbook.md"], tmp_path)
    assert no_model.new == 0 and (tmp_path / "handbook" / "docs.jsonl").exists() and "--endpoint" in no_model.notes[0]

    rep = ingest_usecase("handbook", [RAW / "handbook.md"], tmp_path, endpoint=load_endpoints()["mock"])
    drafts = read_jsonl(tmp_path / "handbook" / "cases.draft.jsonl")
    passages = {c["doc_id"]: c["text"] for c in chunks}
    assert rep.new == len(drafts) >= 3 and all(d["meta"]["generated_by"] == "llm:mock" for d in drafts)
    for d in drafts:                                             # every kept draft quotes the passage it cites
        assert d["meta"]["evidence"] in passages[d["reference"]["gold_doc_ids"][0]]
    assert any("evidence not found verbatim" in x for x in rep.dropped), "the mock's made-up pair must be rejected"


def test_inputs_without_answers_are_not_turned_into_gold_by_rule(tmp_path):
    rep = ingest_usecase("q-only", [RAW / "questions-only.csv"], tmp_path)
    assert rep.new == 0 and "no expected answer" in rep.notes[0] and not (tmp_path / "q-only" / "cases.draft.jsonl").exists()
    rep = ingest_usecase("q-only", [RAW / "questions-only.csv"], tmp_path, endpoint=load_endpoints()["mock"])
    assert rep.new == 2 and read_jsonl(tmp_path / "q-only" / "cases.draft.jsonl")[0]["meta"]["generated_by"] == "llm:mock"


def test_inbox_folder_with_ingest_yaml_and_xlsx(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    box = tmp_path / "inbox" / "support"
    box.mkdir(parents=True)
    wb = openpyxl.Workbook()
    wb.active.append(["客戶提問", "標準回覆"])
    wb.active.append(["營業時間到幾點？", "晚上 9 點"])
    wb.save(box / "data.xlsx")
    (box / "ingest.yaml").write_text("columns: {input: 客戶提問, answer: 標準回覆}\n", encoding="utf-8")
    assert read_table(box / "data.xlsx") == [{"客戶提問": "營業時間到幾點？", "標準回覆": "晚上 9 點"}]
    assert main(["ingest", str(tmp_path / "inbox"), "--out", str(tmp_path / "usecases")]) == 0
    assert read_jsonl(tmp_path / "usecases" / "support" / "cases.draft.jsonl")[0]["reference"]["answer"] == "晚上 9 點"


def test_sensitive_patterns():
    assert sensitive_flags({"input": "聯絡 a.b@example.com"}) == ["email"]
    assert sensitive_flags({"input": "身分證 A123456789"}) == ["tw_national_id"]
    assert sensitive_flags({"input": "日期 2026-12-13，數量 800 元"}) == []


def test_ui_skips_a_use_case_that_only_has_drafts(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    import shutil
    shutil.copytree(ROOT / "usecases" / "binary-escalation", tmp_path / "binary-escalation")
    ingest_usecase("drafts-only", [RAW / "faq.csv"], tmp_path)
    b = bundle.build(tmp_path, preview_cases=1)
    assert [u["id"] for u in b["usecases"]] == ["binary-escalation"]
    assert b["load_errors"][0]["id"] == "drafts-only" and "aief approve" in b["load_errors"][0]["error"]
