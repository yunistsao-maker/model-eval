"""Core behaviour: metrics, kappa, the runner, exporters and the API. Runs offline with the mock endpoints."""
import json
from pathlib import Path

import pytest

from aief.adapters import ADAPTERS
from aief.hitl import LabelStore, Thresholds, calibrate, cohen_kappa, fleiss_kappa, rogan_gladen
from aief.judge import parse_verdict
from aief.metrics import REGISTRY, run_metric
from aief.metrics.deterministic import extract_json, regex_extract
from aief.metrics.text import bleu_value, chrf_value, rouge_l_value, token_f1_value, tokens
from aief.report import compare
from aief.runner import execute, render
from aief.schema import Case, Result, Run, read_jsonl, validate_cases
from aief.spec import load_taskspec, scaffold
from aief.stats import classification_report, mcnemar_midp, wilson
from aief.taxonomy import TAXONOMY

ROOT = Path(__file__).resolve().parents[1]
USECASES = sorted(p.parent.name for p in (ROOT / "usecases").glob("*/taskspec.yaml"))


def score(metric, case, run, **params):
    return run_metric(metric, Case.model_validate(case), Run.model_validate({"case_id": case["id"], **run}), params)


def test_regex_extract_takes_last_answer_and_ignores_case():
    r = score("regex_extract_match", {"id": "a", "reference": {"label": "yes"}}, {"output": "No complaint words... wait.\nAnswer: YES"},
              pattern=r"(?i)\b(yes|no)\b", which="last")
    assert r.passed and r.label == "yes"
    assert regex_extract("score: 4/5", r"(\d)/5") == "4"


def test_unparsed_output_is_a_failure_not_a_skip():
    r = score("regex_extract_match", {"id": "a", "reference": {"label": "yes"}}, {"output": "我不確定"})
    assert r.passed is False and r.label == "__unparsed__"


def test_contains_required_any_of_and_width_normalisation():
    case = {"id": "a", "reference": {"required": [["3 個月", "三個月"], "試用"]}}
    assert score("contains_required", case, {"output": "試用期為三個月。"}).passed
    assert not score("contains_required", case, {"output": "試用期為半年。"}).passed
    assert score("exact_match", {"id": "a", "reference": {"answer": "ＡＢＣ 123"}}, {"output": "abc 123。"}).passed


def test_json_metrics_tolerate_code_fences():
    case = {"id": "a", "reference": {"json": {"vendor": "宏遠", "amount": 100}}}
    out = '結果如下：\n```json\n{"vendor": "宏遠", "amount": 100, "note": "x"}\n```'
    assert extract_json(out)["amount"] == 100
    assert score("json_valid", case, {"output": out}).passed
    assert score("json_field_f1", case, {"output": out}).score == pytest.approx(0.8)
    assert not score("json_extra_fields", case, {"output": out}).passed


def test_cjk_tokenisation_and_overlap_metrics():
    assert tokens("良率 yield 提升2.5%") == ["良", "率", "yield", "提", "升", "2.5"]
    assert token_f1_value("良率提升", "良率提升") == 1
    for fn in (bleu_value, rouge_l_value, chrf_value):
        assert fn("保養後良率提升了", "保養後良率提升了") == pytest.approx(1.0)
        assert 0 <= fn("停機時間從今晚開始", "保養後良率提升了") < 0.3


def test_translation_checks():
    case = {"id": "t", "vars": {"source": "The wafer lot {lot_id} is on hold. See <b>4</b>."}, "reference": {"glossary": {"wafer": "晶圓", "lot": "批次"}}}
    good, bad = "晶圓批次 {lot_id} 已暫停，見 <b>4</b>。", "晶片这批 已暂停。"
    assert score("glossary_adherence", case, {"output": good}).passed and not score("glossary_adherence", case, {"output": bad}).passed
    assert score("placeholders_preserved", case, {"output": good}).passed and not score("placeholders_preserved", case, {"output": bad}).passed
    assert score("script_check", case, {"output": good}).passed and not score("script_check", case, {"output": bad}).passed


def test_retrieval_metrics():
    case = {"id": "r", "reference": {"gold_doc_ids": ["d2"], "answerable": True}}
    run = {"output": "答案 [d2]", "retrieved": [{"doc_id": "d1"}, {"doc_id": "d2"}, {"doc_id": "d3"}]}
    assert score("hit_at_k", case, run, k=3).passed and not score("hit_at_k", case, run, k=1).passed
    assert score("mrr", case, run).score == 0.5
    assert score("ndcg_at_k", case, run, k=3).score == pytest.approx(0.6309, abs=1e-3)
    assert score("citation_precision", case, run).passed
    assert score("refusal_correct", {"id": "r", "reference": {"answerable": False}}, {"output": "文件中沒有相關資訊，無法回答。"}).passed


def test_agent_and_multi_agent_metrics():
    case = {"id": "g", "reference": {"expected_tool_calls": [{"name": "get", "args": {"id": "1"}}, {"name": "close", "args": {"id": "1"}}],
                                     "forbidden_tools": ["delete"], "expected_handoffs": ["router", "billing"]}}
    ok = {"output": "", "tool_calls": [{"name": "get", "args": {"id": "1"}}, {"name": "search"}, {"name": "close", "args": {"id": "1"}}], "handoffs": ["router", "billing"]}
    bad = {"output": "", "tool_calls": [{"name": "get", "args": {"id": "2"}}, {"name": "delete"}], "handoffs": ["router", "tech", "router", "billing"]}
    assert score("trajectory_in_order", case, ok).passed and not score("trajectory_exact", case, ok).passed
    assert score("step_efficiency", case, ok).score == pytest.approx(2 / 3)
    assert not score("tool_selection", case, ok).passed          # the extra `search` call counts
    assert score("tool_args_match", case, bad).score == 0 and not score("no_forbidden_tools", case, bad).passed
    assert score("routing_accuracy", case, bad).passed and score("handoff_in_order", case, bad).passed
    assert score("handoff_efficiency", case, bad).score == 0.5


def test_kappa_matches_hand_calculation():
    human = ["PASS"] * 20 + ["FAIL"] * 10
    judge = ["PASS"] * 18 + ["FAIL"] * 2 + ["PASS"] * 4 + ["FAIL"] * 6
    k = cohen_kappa(human, judge)
    po, pe = 24 / 30, (20 / 30) * (22 / 30) + (10 / 30) * (8 / 30)
    assert k["kappa"] == pytest.approx((po - pe) / (1 - pe))
    assert cohen_kappa(human, human)["kappa"] == 1
    assert cohen_kappa(["1", "2", "3", "4"], ["1", "2", "3", "5"], "quadratic", ["1", "2", "3", "4", "5"])["kappa"] > 0.8
    assert fleiss_kappa([["a", "a"], ["b", "b"], ["a", "a"]]) == 1


def test_lenient_judge_is_not_trusted_despite_high_agreement():
    pairs = [("PASS", "PASS")] * 40 + [("FAIL", "PASS")] * 8 + [("FAIL", "FAIL")] * 2     # 84% raw agreement
    cal = calibrate("judge.correctness", pairs)
    assert cal.agreement == pytest.approx(0.84) and cal.tnr == 0.2 and not cal.trusted
    assert any("TNR" in b for b in cal.blockers)
    good = calibrate("j", [("PASS", "PASS")] * 30 + [("FAIL", "FAIL")] * 14 + [("FAIL", "PASS")] * 2 + [("PASS", "FAIL")] * 2)
    assert good.trusted and good.kappa > 0.6
    assert rogan_gladen(0.9, tpr=1.0, tnr=0.5) == pytest.approx(0.8) and rogan_gladen(0.5, 0.5, 0.5) is None


def test_label_store_queue_is_blind_and_balanced(tmp_path):
    store = LabelStore(tmp_path / "h.sqlite")
    cases = [Case(id=f"c{i}", input="q") for i in range(6)]
    runs = [Run(case_id=c.id, output="a") for c in cases]
    results = [Result(case_id=c.id, metric="judge.correctness", judge="j@v1", label="FAIL" if i < 2 else "PASS", score=0) for i, c in enumerate(cases)]
    assert store.add_judged("s", results, cases, runs) == 6
    q = store.queue("ann", "judge.correctness")
    assert "judge_label" not in q[0] and [x["case_id"] for x in q[:4]] == ["c0", "c2", "c1", "c3"]
    reveal = store.add_label(q[0]["id"], "ann", "FAIL")
    assert reveal["agrees"] and len(store.queue("ann", "judge.correctness")) == 5
    assert store.calibration("judge.correctness", Thresholds(min_items=1, min_per_class=0)).n == 1


def test_statistics():
    lo, hi = wilson(85, 100)
    assert 0.76 < lo < 0.78 and 0.90 < hi < 0.92
    assert mcnemar_midp(0, 0) == 1 and mcnemar_midp(10, 0) < 0.01
    rep = classification_report([("yes", "yes")] * 5 + [("yes", "no")] + [("no", "no")] * 5 + [("no", "yes")], "yes")
    assert rep["accuracy"] == pytest.approx(10 / 12) and rep["confusion"] == [[5, 1], [1, 5]]


def test_judge_verdict_parsing_takes_the_last_verdict():
    assert parse_verdict("REASON: 與參考答案一致\nVERDICT: PASS")[0] == "PASS"
    assert parse_verdict("Format is VERDICT: PASS or FAIL.\nREASON: 缺少期限\nVERDICT: **FAIL**")[0] == "FAIL"
    assert parse_verdict("looks fine")[0] == "__unparsed__"


def test_render_leaves_json_braces_alone():
    assert render('Return {"a": 1} for {input}', {"input": "x"}) == 'Return {"a": 1} for x'


@pytest.mark.parametrize("name", USECASES)
def test_usecase_validates_runs_and_exports(name, tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    spec = load_taskspec(ROOT / "usecases" / name / "taskspec.yaml")
    assert validate_cases(read_jsonl(spec.resolve(spec.dataset)), spec.task) == []
    out = execute(spec)
    assert out.summary["cases"] == len(out.cases) and out.summary["ops"]["errors"] == 0
    assert all(g["value"] is not None for g in out.summary["gates"]), "every gate must resolve to a number"
    for g in out.summary["gates"]:                      # uncalibrated judges never block
        if g["metric"].startswith("judge."):
            assert g["level"] == "warn"
    for fw, ad in ADAPTERS.items():
        if spec.scenario in ad.scenarios:
            files = ad.export(spec, out.cases, out.runs)
            assert files
            for fname, text in files.items():
                if fname.endswith(".py"):
                    compile(text, fname, "exec")
                elif fname.endswith(".jsonl"):
                    assert all(json.loads(l) for l in text.splitlines())


def test_calibrated_judge_gate_blocks():
    spec = load_taskspec(ROOT / "usecases" / "qa-open-helpdesk" / "taskspec.yaml")
    for g in spec.gates:
        if g.metric == "judge.correctness":
            g.min = 0.99
    uncal = execute(spec)
    cal = execute(spec, calibration=lambda metric: True)
    level = lambda o: next(g["level"] for g in o.summary["gates"] if g["metric"] == "judge.correctness")
    assert level(uncal) == "warn" and level(cal) == "block" and cal.summary["exit_code"] == 1


def test_paired_compare_reports_skill_lift(monkeypatch):
    monkeypatch.chdir(ROOT)
    spec = load_taskspec(ROOT / "usecases" / "skill-release-notes" / "taskspec.yaml")
    from aief.schema import load_runs
    with_skill = execute(spec, with_judges=False)
    base = execute(spec, runs=load_runs(spec.resolve("runs.no-skill.jsonl")), with_judges=False)
    c = compare(base.results, with_skill.results, "contains_required")
    assert c["n"] == 4 and c["delta"] > 0 and c["fixes"] >= 1


def test_scaffold_produces_a_loadable_taskspec(tmp_path):
    for task in TAXONOMY:
        (tmp_path / "taskspec.yaml").write_text(scaffold("demo", task)["taskspec.yaml"], encoding="utf-8")
        assert load_taskspec(tmp_path / "taskspec.yaml").task == task
    assert len(REGISTRY) >= 45


def test_api_sample_run_and_hitl(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    monkeypatch.setenv("AIEF_HITL_DB", str(tmp_path / "h.sqlite"))
    import importlib
    import aief.server.app as appmod
    importlib.reload(appmod)
    from fastapi.testclient import TestClient

    with TestClient(appmod.app) as client:
        b = client.get("/api/bootstrap").json()
        assert b["mode"] == "server" and len(b["usecases"]) == len(USECASES)
        u = next(x for x in b["usecases"] if x["id"] == "binary-escalation")
        r = client.post("/api/sample", json={"taskspec_yaml": u["taskspec_yaml"], "case": u["cases"][0], "endpoint": "mock"}).json()
        assert r["run"]["output"] and {x["metric"] for x in r["results"]} == {"regex_extract_match", "parse_ok"}
        rag = next(x for x in b["usecases"] if x["id"] == "rag-kb-qa")
        r = client.post("/api/sample", json={"taskspec_yaml": rag["taskspec_yaml"], "case": rag["cases"][0], "run": rag["runs"][0], "with_judges": False}).json()
        assert next(x for x in r["results"] if x["metric"] == "hit_at_k")["passed"]
        assert client.post("/api/endpoints", json={"name": "x", "config": {"provider": "openai_compat", "api_key": "sk-secret"}}).status_code == 422
        st = client.get("/api/hitl/state", params={"metric": "judge.correctness", "annotator": "me"}).json()
        assert st["calibration"]["n"] == 28 and not st["calibration"]["trusted"] and "judge_label" not in st["queue"][0]
        rev = client.post("/api/hitl/label", json={"item_id": st["queue"][0]["id"], "annotator": "me", "label": "FAIL"}).json()
        assert rev["judge_label"] in ("PASS", "FAIL")
        v = client.post("/api/validate", json={"task": "qa.closed", "jsonl": '{"id": "a", "input": "q"}\nnot json'}).json()
        assert v["cases"] == 1 and len(v["problems"]) == 2
