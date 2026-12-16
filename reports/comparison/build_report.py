"""Build one HTML slide deck that compares the Amazon Bedrock and Google Cloud evaluations of benchmarks/csp-baseline.

Both clouds scored the same 30 controlled responses per dataset, and the answer key gives the right verdict, so
every evaluator metric of either cloud can be put on the same scale: does it fail the planted defects and pass the
good responses?

Inputs (nothing is re-run):
  reports/bedrock-csp-baseline/results/<ds>.ctl.json        Bedrock Model Evaluation, judge Claude Sonnet 4.6
  reports/bedrock-csp-baseline/results/10-agent.agentcore.json   AgentCore Evaluate (agent trajectories)
  benchmarks/csp-baseline/results/gcp/<ds>.results.json     Google Cloud Gen AI evaluation service

Usage: python build_report.py [--only 05-qa-open,09-rag]
"""
import argparse, importlib.util, json, pathlib, re

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
DATA = ROOT / "benchmarks" / "csp-baseline" / "datasets"
AWS = HERE.parent / "bedrock-csp-baseline" / "results"
GCP = ROOT / "benchmarks" / "csp-baseline" / "results" / "gcp"
GCP_SCRIPT = ROOT / "scripts" / "run_gcp_offline_eval.py"

# Pass rules. AWS: the same thresholds as the Bedrock deck. GCP: score 1.0, as in results/gcp/report.md.
AWS_PASS = {"csp_verdict": 1.0, "Builtin.Correctness": 1.0, "Builtin.FollowingInstructions": 1.0, "Builtin.Completeness": 0.75,
            "Builtin.Faithfulness": 0.75, "Builtin.Helpfulness": 0.67, "Builtin.ProfessionalStyleAndTone": 0.75,
            "AgentCore.Correctness": 1.0, "AgentCore.GoalSuccessRate": 1.0, "AgentCore.TrajectoryExactOrderMatch": 1.0,
            "AgentCore.TrajectoryInOrderMatch": 1.0}
GCP_PASS = 1.0
SKIP_AWS = {"Builtin.Refusal"}  # not a pass/fail metric: 1 means the response refused

NOTES = {
    "01-classification-binary": [
        "Every evaluator on both clouds gets all 30 cases right: 9/9 defects caught, no good response rejected.",
        "A yes/no label is easy to grade. Google's exact_match, a plain string compare with no LLM, does as well as any judge.",
    ],
    "02-classification-multiclass": [
        "All evaluators are perfect except Bedrock's built-in FollowingInstructions, which caught 0 of 9 wrong labels.",
        "That is expected: FollowingInstructions checks whether the answer has the requested form (one label from the list), not whether it is the right label. Use Correctness or csp_verdict for this task.",
    ],
    "03-extraction-structured": [
        "Bedrock Correctness, csp_verdict (Sonnet and GPT 5.5) and both Google metrics are perfect.",
        "Bedrock Completeness caught only 1 of 9 defects: a JSON with a wrong amount or date is still “complete”. FollowingInstructions missed 2 of 9 for the same reason.",
    ],
    "04-qa-closed": [
        "Both clouds have perfect evaluators: Bedrock csp_verdict (Sonnet and GPT 5.5), Google final_response_match and general_quality.",
        "Bedrock Correctness caught all 9 defects, but one case returned no score (error), so its agreement is 29/30. Completeness caught only 3 of 9 wrong answers.",
    ],
    "05-qa-open": [
        "Every evaluator on both clouds catches all 12 planted defects. They differ only in how many good responses they wrongly reject.",
        "Bedrock's built-in Correctness and Completeness get all 30 cases right. Google's best, final_response_match, rejects 2 of 18 good responses.",
        "The strictest evaluators are Bedrock's custom csp_verdict (7 rejected with Sonnet, 15 with GPT 5.5) and Google's general_quality (10 rejected). They apply the prompt's “two or three sentences” rule literally and fail one-sentence answers; csp_verdict does so because its criteria name the length.",
    ],
    "06-translation": [
        "Bedrock Correctness, csp_verdict (Sonnet and GPT 5.5) and all three Google metrics are perfect.",
        "Bedrock Completeness (6/9) and FollowingInstructions (7/9) miss wrong numbers and mistranslations: the translation is full and in the right language, just wrong.",
    ],
    "07-summarization": [
        "Bedrock Correctness and csp_verdict (Sonnet and GPT 5.5) and Google general_quality are perfect.",
        "Bedrock Faithfulness caught only 5 of 12, missing hallucinations and wrong numbers it should be built for. Here it has no source context to check against (BYOI without context), which likely explains it.",
        "Google final_response_match rejects 1 good summary; instruction_following misses 1 omission.",
    ],
    "08-generation-open": [
        "Perfect: Bedrock csp_verdict (Sonnet and GPT 5.5), FollowingInstructions, and Google general_quality.",
        "Bedrock Correctness rejects 2 good drafts, since open generation has many right answers. ProfessionalStyleAndTone caught only 4 of 11 because it grades tone, not content.",
        "Google final_response_match and instruction_following each reject 1 good response.",
    ],
    "09-rag": [
        "Perfect: Bedrock Correctness and csp_verdict (Sonnet and GPT 5.5), Google final_response_match.",
        "The grounding-style metrics miss incomplete answers on both clouds: Bedrock Faithfulness (6/9, also 1 good rejected) and Google grounding (7/9). An answer can be fully supported by the context and still leave things out.",
        "Bedrock Completeness caught 7 of 9; Google general_quality rejects 1 good answer.",
    ],
    "10-agent": [
        "The hardest use case: no evaluator on either cloud is perfect.",
        "Answer-based judges (Bedrock Correctness and csp_verdict, AgentCore Correctness, Google final_response_quality) miss wrong_order and extra_call, because the final answer is still right.",
        "AgentCore TrajectoryExactOrderMatch catches exactly those two but misses wrong_args and wrong_final, so the two kinds of metrics complement each other.",
        "Google final_response_match catches 8 of 9 (misses extra_call) with nothing rejected. GPT 5.5 csp_verdict also catches 8 of 9 but rejects 4 good runs. tool_use_quality caught only 2 of 8.",
    ],
}


def load_template():
    spec = importlib.util.spec_from_file_location("bedrock_report", HERE.parent / "bedrock-csp-baseline" / "build_report.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.TEMPLATE, mod.METRIC_DEFS


def between(text, start, end):
    i = text.index(start)
    return text[i:text.index(end, i)]


def gcp_metric_code(ds):
    src = GCP_SCRIPT.read_text(encoding="utf-8")
    m = re.search(r'"%s":\s*\[(.*?)\]' % re.escape(ds), src, re.S)
    return [l.strip().rstrip(",") for l in m.group(1).strip().splitlines() if l.strip()] if m else []


def aws_duration(get_response):
    from datetime import datetime
    try:
        a, b = (datetime.fromisoformat(str(get_response[k])) for k in ("creationTime", "lastModifiedTime"))
        return round((b - a).total_seconds())
    except Exception:
        return None


def build_dataset(ds, aws_defs):
    spec = (DATA / ds / "taskspec.yaml").read_text(encoding="utf-8")
    title = re.search(r'^title:\s*"?(.*?)"?\s*$', spec, re.M).group(1)
    key = [json.loads(l) for l in open(DATA / ds / "answer_key.jsonl", encoding="utf-8")]
    sent = [json.loads(l) for l in open(DATA / ds / "gcp" / "byoi.jsonl", encoding="utf-8")]
    aws = json.loads((AWS / f"{ds}.ctl.json").read_text(encoding="utf-8"))
    gcp = json.loads((GCP / f"{ds}.results.json").read_text(encoding="utf-8"))
    ac_path = AWS / f"{ds}.agentcore.json"
    ac = json.loads(ac_path.read_text(encoding="utf-8")) if ac_path.exists() else None

    evaluators = [{"cloud": "aws", "metric": m, "threshold": AWS_PASS.get(m, 1.0), "kind": "custom judge prompt" if m == "csp_verdict" else "built-in judge"}
                  for m in aws["metrics"] if m not in SKIP_AWS]
    gpt_path = AWS / "gpt55" / f"{ds}.ctl.json"
    gpt = json.loads(gpt_path.read_text(encoding="utf-8")) if gpt_path.exists() else None
    if gpt:
        evaluators.append({"cloud": "aws", "metric": "csp_verdict·GPT-5.5", "threshold": 1.0, "kind": "custom judge prompt, GPT 5.5 via Converse (not an evaluation job)"})
    if ac:
        evaluators += [{"cloud": "aws", "metric": "AgentCore." + e.split(".", 1)[1], "threshold": 1.0, "kind": "AgentCore"} for e in ac["evaluators"]]
    evaluators += [{"cloud": "gcp", "metric": s["metric_name"], "threshold": GCP_PASS,
                    "kind": "computation" if s["metric_name"] == "exact_match" else "predefined judge"} for s in gcp["summary_metrics"]]

    ac_rows = {r["scenario_id"]: r for r in ac["rows"]} if ac else {}
    rows = []
    for i, k in enumerate(key):
        a = aws["rows"][i] or {}
        g = gcp["cases"][i]
        assert g["id"] == k["id"], (ds, i)
        scores = {}
        for m, v in (a.get("scores") or {}).items():
            if m not in SKIP_AWS:
                scores["aws:" + m] = {"value": v.get("value"), "text": v.get("explanation") or ""}
        if gpt:
            gv = gpt["rows"][i]["scores"]["csp_verdict"]
            scores["aws:csp_verdict·GPT-5.5"] = {"value": gv.get("value"), "text": gv.get("explanation") or ""}
        for e, v in (ac_rows.get(k["id"], {}).get("scores") or {}).items():
            scores["aws:AgentCore." + e.split(".", 1)[1]] = {"value": v.get("value"), "text": v.get("explanation") or "", "error": v.get("error")}
        for m, v in g["metrics"].items():
            scores["gcp:" + m] = {"value": v.get("score"), "text": v.get("explanation") or "", "rubrics": v.get("rubric_verdicts") or [],
                                  "error": v.get("error_message")}
        rows.append({"line": i + 1, "id": k["id"], "lang": k["lang"], "expected": k["expected_verdict"], "defect": k["defect"],
                     "prompt": sent[i].get("prompt"), "reference": sent[i].get("reference"), "response": sent[i].get("response"),
                     "scores": scores})

    judge_prompt = aws["request"]["evaluationConfig"]["automated"]["customMetricConfig"]["customMetrics"][0]["customMetricDefinition"]["instructions"]
    return {"ds": ds, "title": title, "evaluators": evaluators, "rows": rows, "notes": NOTES.get(ds, []),
            "aws": {"job": aws["request"]["jobName"], "judge": aws["request"]["evaluationConfig"]["automated"]["evaluatorModelConfig"]["bedrockEvaluatorModels"][0]["modelIdentifier"],
                    "seconds": aws_duration(aws["get_response"]), "judge_prompt": judge_prompt,
                    "request": aws["request"], "sample_input": aws["sample_input_record"], "sample_output": aws["sample_output_record"],
                    "metric_defs": {m: aws_defs.get(m, ["", "", ""])[1] for m in aws["metrics"]}},
            "gcp": {"seconds": gcp.get("elapsed_sec"), "metric_code": gcp_metric_code(ds), "sample_input": sent[0], "sample_output": gcp["cases"][0],
                    "summary_metrics": gcp["summary_metrics"]}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="comma-separated dataset folders; default all ten")
    a = ap.parse_args()
    only = [x for x in a.only.split(",") if x]
    tpl, aws_defs = load_template()
    names = [p.name for p in sorted(DATA.iterdir()) if p.is_dir() and (not only or p.name in only)]
    payload = {"datasets": [build_dataset(ds, aws_defs) for ds in names], "preview": bool(only)}
    style = between(tpl, "<style>", "</style>") + "</style>"
    helpers = between(tpl, "// ---------- tiny DOM helper", "// ---------- grouped horizontal bar chart")
    nav = between(tpl, "// ---------- navigation ----------", "</script>")
    html = (PAGE.replace("/*__STYLE__*/", style).replace("/*__HELPERS__*/", helpers).replace("/*__NAV__*/", nav)
            .replace("/*__DATA__*/null", json.dumps(payload, ensure_ascii=False, default=str).replace("</", "<\\/")))
    out = HERE / "report.html"
    out.write_text(html, encoding="utf-8")
    print("wrote", out, f"{len(html) / 1e6:.1f} MB", "datasets:", ", ".join(names))


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AWS vs Google Cloud evaluation · csp-baseline</title>
/*__STYLE__*/
<style>
.cloud{display:inline-flex;align-items:center;gap:6px;font-weight:600}
.cloud .key{width:10px;height:10px}
.vgrid{border-collapse:separate;border-spacing:2px;font-size:12px}
.vgrid th{font-size:11px;font-weight:600;color:var(--text-secondary);padding:2px 4px;vertical-align:bottom;border:none}
.vgrid th.rot{height:150px;white-space:nowrap;padding:0}
.vgrid th.rot>div{transform:translate(10px,-4px) rotate(-55deg);transform-origin:left bottom;width:24px}
.vgrid td{border:none;padding:0}
.vc{width:26px;height:22px;border-radius:4px;display:flex;align-items:center;justify-content:center;font-size:12px;font-weight:700;background:var(--surface-2);color:var(--text-secondary);cursor:pointer}
.vc.ok{color:var(--good-ink)}
.vc.wrong{background:color-mix(in srgb,var(--critical) 22%,transparent);color:var(--critical);outline:1px solid color-mix(in srgb,var(--critical) 60%,transparent)}
.vc.err{background:var(--surface-2);color:var(--text-secondary)}
.vgrid td.lab{font-size:12px;padding-right:8px;white-space:nowrap;color:var(--text-primary)}
.vgrid td.sep{width:8px}
.vgrid tr:hover td.lab{font-weight:700}
.twocol{display:grid;grid-template-columns:1fr 1fr;gap:16px}
.cloudhead{display:flex;align-items:center;gap:8px;margin:0 0 6px}
.cloudhead h3{margin:0}
.preview{background:color-mix(in srgb,var(--warning) 25%,transparent);border-radius:8px;padding:6px 10px;font-size:12.5px;margin-bottom:8px}
</style>
</head>
<body>
<div id="deck"></div>
<div id="nav">
  <button class="btn" id="prev" aria-label="Previous slide">◀</button>
  <button class="btn" id="next" aria-label="Next slide">▶</button>
  <span id="counter"></span>
  <select id="jump" aria-label="Jump to slide"></select>
  <span class="spacer"></span>
  <span class="muted small">Keys: <span class="kbd">←</span> <span class="kbd">→</span> · click cells, rows and ▸ sections</span>
  <button class="btn" id="theme" aria-label="Toggle dark mode">◐ Theme</button>
</div>
<div id="tip" role="tooltip"></div>
<script id="data" type="application/json">/*__DATA__*/null</script>
<script>
"use strict";
const D = JSON.parse(document.getElementById("data").textContent);
const deck = document.getElementById("deck");
const slides = [];
const pct = v => v == null ? "–" : (Math.round(v * 1000) / 10) + "%";
const f2 = v => v == null ? "–" : (Math.round(v * 100) / 100).toFixed(2);
const CLOUD = {aws: {name: "Amazon Bedrock", color: "var(--series-1)"}, gcp: {name: "Google Cloud", color: "var(--series-2)"}};

/*__HELPERS__*/

function addSlide(title, build) { const el = h("section", {class: "slide", "aria-label": title}); slides.push({title, el, build, built: false}); deck.append(el); }
function tile(v, l, d) { return h("div", {class: "tile"}, h("div", {class: "v"}, v), h("div", {class: "l"}, l), d ? h("div", {class: "d"}, d) : null); }
const cloudTag = c => h("span", {class: "cloud"}, h("span", {class: "key", style: `background:${CLOUD[c].color}`}), CLOUD[c].name);
const evKey = e => `${e.cloud}:${e.metric}`;
const evLabel = e => e.metric.replace("Builtin.", "").replace(/_v\d+$/, "").replace("AgentCore.", "AgentCore ").replace("TrajectoryExactOrderMatch", "TrajExactOrder").replace("TrajectoryInOrderMatch", "TrajInOrder").replace("GoalSuccessRate", "GoalSuccess");
const inLang = (r, lang) => lang === "all" || r.lang === lang;
function verdictOf(r, e) { const s = r.scores[evKey(e)]; if (!s || s.value == null) return null; return s.value >= e.threshold ? "pass" : "fail"; }
function score(ds, e, lang) {
  const c = {tp: 0, fn: 0, tn: 0, fp: 0, err: 0};
  ds.rows.filter(r => inLang(r, lang)).forEach(r => { const v = verdictOf(r, e); if (v == null) { c.err++; return; }
    if (r.expected === "fail") c[v === "fail" ? "tp" : "fn"]++; else c[v === "pass" ? "tn" : "fp"]++; });
  c.n = c.tp + c.fn + c.tn + c.fp; c.agreement = c.n ? (c.tp + c.tn) / c.n : null;
  c.recall = c.tp + c.fn ? c.tp / (c.tp + c.fn) : null; c.frr = c.fp + c.tn ? c.fp / (c.fp + c.tn) : null;
  return c;
}
function bestOf(ds, cloud, lang = "all") {
  return ds.evaluators.filter(e => e.cloud === cloud).map(e => ({e, c: score(ds, e, lang)}))
    .sort((x, y) => (y.c.agreement ?? -1) - (x.c.agreement ?? -1) || x.c.fp - y.c.fp)[0];
}

// horizontal bars, one bar per evaluator, coloured by cloud
function evalBars(items) {
  const labelW = 170, W = 660, bh = 14, gap = 8, top = 4, plotW = 270, textX = labelW + plotW + 12;
  const H = top + items.length * (bh + gap) + 20;
  const svg = s("svg", {viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Agreement with the answer key per evaluator"});
  [0, .25, .5, .75, 1].forEach(t => { const x = labelW + t * plotW;
    svg.append(s("line", {x1: x, x2: x, y1: 0, y2: H - 16, stroke: "var(--line)"}), s("text", {x, y: H - 3, "text-anchor": "middle"}, pct(t))); });
  items.forEach((it, i) => {
    const y = top + i * (bh + gap), w = Math.max(2, (it.value ?? 0) * plotW), r = Math.min(4, w / 2);
    svg.append(s("text", {x: labelW - 10, y: y + bh - 3, "text-anchor": "end"}, it.label));
    svg.append(s("path", {d: `M${labelW},${y} H${labelW + w - r} Q${labelW + w},${y} ${labelW + w},${y + r} V${y + bh - r} Q${labelW + w},${y + bh} ${labelW + w - r},${y + bh} H${labelW} Z`, fill: CLOUD[it.cloud].color}));
    svg.append(s("text", {x: textX, y: y + bh - 3, class: "val"}, it.text));
    const hit = s("rect", {x: 0, y: y - 3, width: W, height: bh + 6, fill: "transparent", tabindex: 0});
    hit.addEventListener("pointermove", ev => showTip(ev, it.tip)); hit.addEventListener("pointerleave", hideTip);
    hit.addEventListener("focus", ev => { const b = ev.target.getBoundingClientRect(); showTip({clientX: b.left + 200, clientY: b.top}, it.tip); }); hit.addEventListener("blur", hideTip);
    svg.append(hit);
  });
  return h("div", {class: "chart"}, h("div", {class: "small"}, ["aws", "gcp"].map(c => h("span", {class: "chip"}, h("span", {class: "key", style: `background:${CLOUD[c].color}`}), CLOUD[c].name))), svg);
}

// ======================= Title =======================
addSlide("Title", el => {
  el.append(
    h("div", {class: "kicker"}, "Amazon Bedrock vs Google Cloud · same responses, same answer key"),
    h("h1", {}, "Which cloud evaluator gets the verdict right?"),
    D.preview ? h("div", {class: "preview"}, `Design preview: ${D.datasets.map(d => d.ds).join(", ")} only.`) : null,
    h("p", {class: "sub"}, "Both clouds scored the identical controlled responses of benchmarks/csp-baseline: hand-written answers, about a third with one planted defect. The answer key says which, so every evaluator of either cloud is graded the same way: does it fail the defects and pass the good responses?"),
    h("div", {class: "twocol"},
      h("div", {class: "tile"}, h("div", {class: "cloudhead"}, cloudTag("aws")), h("ul", {class: "small", style: "margin:0;padding-left:18px"},
        h("li", {}, "Bedrock Model Evaluation (LLM-as-a-judge) jobs, us-east-1"),
        h("li", {}, "Judge: Claude Sonnet 4.6, named in the job request"),
        h("li", {}, "Extra: the same csp_verdict prompt judged by GPT 5.5 through the Converse API (Bedrock jobs reject GPT 5.5 as evaluator in this account)"),
        h("li", {}, "Metrics: built-in (Correctness, Completeness, …) plus one custom pass/fail prompt, csp_verdict, written for this benchmark"),
        h("li", {}, "Agent: AgentCore Evaluate on the recorded tool-call trajectories"))),
      h("div", {class: "tile"}, h("div", {class: "cloudhead"}, cloudTag("gcp")), h("ul", {class: "small", style: "margin:0;padding-left:18px"},
        h("li", {}, "Gen AI evaluation service, client.evals.evaluate(), us-central1"),
        h("li", {}, "Judge: the service default (no model named in the call or recorded)"),
        h("li", {}, "Metrics: Google's predefined ones (final_response_match, general_quality, …); rubric metrics write their own rubrics per case"),
        h("li", {}, "Agent: tool_use_quality and final_response_quality on the same trajectories")))),
    h("h3", {}, "How to read the comparison"),
    h("table", {}, h("tr", {}, h("th", {}, "Figure"), h("th", {}, "Meaning")),
      h("tr", {}, h("td", {}, h("b", {}, "Agreement with key")), h("td", {}, "share of cases where the evaluator's pass/fail equals the answer key")),
      h("tr", {}, h("td", {}, h("b", {}, "Defects caught")), h("td", {}, "planted defects the evaluator failed (higher is better)")),
      h("tr", {}, h("td", {}, h("b", {}, "Good rejected")), h("td", {}, "good responses the evaluator failed (lower is better)")),
      h("tr", {}, h("td", {}, h("b", {}, "Pass rule")), h("td", {}, "Bedrock: the thresholds of the Bedrock deck (csp_verdict = 1, Correctness = 1, Completeness ≥ 0.75, …). Google Cloud: score = 1.0, as in results/gcp/report.md."))),
    h("p", {class: "muted small", style: "margin-top:10px"}, "Only the controlled responses are compared: the Claude Sonnet answers were scored on Bedrock only. With 30 cases per dataset, a difference of one or two cases is within noise."));
});

// ======================= Summary =======================
addSlide("Summary", el => {
  el.append(h("div", {class: "kicker"}, "All use cases · controlled responses · 30 cases each"), h("h2", {}, "Best evaluator per cloud, per use case"));
  const cell = b => h("td", {}, h("div", {}, h("b", {}, evLabel(b.e)), " ", h("span", {class: b.c.agreement === 1 ? "pill-ok" : "pill-bad"}, b.c.agreement === 1 ? "✓ " + pct(1) : "✗ " + pct(b.c.agreement))),
    h("div", {class: "small muted"}, `${b.c.tp}/${b.c.tp + b.c.fn} caught · ${b.c.fp} rejected`));
  const perfect = (ds, c) => ds.evaluators.filter(e => e.cloud === c && score(ds, e, "all").agreement === 1).length + " / " + ds.evaluators.filter(e => e.cloud === c).length;
  const tbl = h("table", {}, h("tr", {}, h("th", {}, "Use case"), h("th", {}, cloudTag("aws"), " best"), h("th", {}, cloudTag("gcp"), " best"), h("th", {class: "num"}, "Bedrock evaluators perfect"), h("th", {class: "num"}, "Google evaluators perfect")));
  D.datasets.forEach(ds => { const tr = h("tr", {class: "click", tabindex: 0, title: "Open this use case", onclick: () => go(ds._first), onkeydown: ev => { if (ev.key === "Enter") go(ds._first); }},
    h("td", {title: ds.title}, h("b", {}, ds.ds)), cell(bestOf(ds, "aws")), cell(bestOf(ds, "gcp")), h("td", {class: "num"}, perfect(ds, "aws")), h("td", {class: "num"}, perfect(ds, "gcp"))); tbl.append(tr); });
  el.append(h("div", {class: "row"}, h("div", {class: "col"}, tbl, h("p", {class: "small muted"}, "Click a row to open that use case. Best = highest agreement with the answer key, ties broken by fewer good responses rejected.")),
    h("div", {class: "col", style: "max-width:430px"}, h("h3", {}, "Takeaways"), h("ul", {class: "small", style: "margin:0;padding-left:18px"},
      h("li", {style: "margin:4px 0"}, "For use cases 01 to 09 both clouds have at least one evaluator that matches the answer key on all 30 cases, except 05 on Google (best rejects 2 good answers)."),
      h("li", {style: "margin:4px 0"}, "Bedrock's built-in Correctness and the custom csp_verdict prompt are the most reliable Bedrock choices; Google's final_response_match (with a reference) is the most reliable Google choice."),
      h("li", {style: "margin:4px 0"}, "Narrow built-ins grade only what their name says: Completeness, FollowingInstructions, Faithfulness, grounding and ProfessionalStyleAndTone pass wrong but well-formed answers."),
      h("li", {style: "margin:4px 0"}, "Open-ended answers (05) expose strictness: prompt-length rules make csp_verdict and general_quality reject good answers; GPT 5.5 is stricter than Sonnet 4.6."),
      h("li", {style: "margin:4px 0"}, "Agents (10): no single evaluator is enough. Combine an answer check with a trajectory check (AgentCore TrajectoryExactOrderMatch)."),
      h("li", {style: "margin:4px 0"}, "30 cases per use case: a difference of one or two cases is within noise.")))));
});

// ======================= Per use case =======================
D.datasets.forEach(ds => {
  ds._first = slides.length;
  addSlide(`${ds.ds} · scoreboard`, el => buildScore(el, ds));
  addSlide(`${ds.ds} · case by case`, el => buildCases(el, ds));
  addSlide(`${ds.ds} · how each cloud was called`, el => buildSetup(el, ds));
});
function header(el, ds, part) { el.append(h("div", {class: "kicker"}, `${ds.ds} · ${part} · Bedrock vs Google Cloud`), h("h2", {}, ds.title)); }
function seg(label, opts, cur, onPick) {
  const g = h("div", {class: "seg", role: "group", "aria-label": label});
  opts.forEach(([k, l]) => g.append(h("button", {"aria-pressed": k === cur ? "true" : "false", onclick: ev => { [...g.children].forEach(b => b.setAttribute("aria-pressed", "false")); ev.currentTarget.setAttribute("aria-pressed", "true"); onPick(k); }}, l)));
  return g;
}

function buildScore(el, ds) {
  header(el, ds, "1 / 3 scoreboard");
  let lang = "all";
  const body = h("div", {});
  el.append(h("div", {class: "toolbar"}, h("span", {class: "muted small"}, "Language"), seg("Language", [["all", "All 30"], ["zh-TW", "zh-TW (20)"], ["en", "English (10)"]], lang, k => { lang = k; render(); })), body);
  function render() {
    const ba = bestOf(ds, "aws", lang), bg = bestOf(ds, "gcp", lang);
    const head = (c, b) => h("div", {class: "tile"}, h("div", {class: "cloudhead"}, cloudTag(c), h("span", {class: "muted small"}, "best evaluator: " + evLabel(b.e))),
      h("div", {class: "row", style: "gap:22px"},
        h("div", {}, h("div", {class: "v"}, pct(b.c.agreement)), h("div", {class: "l"}, "agreement with key")),
        h("div", {}, h("div", {class: "v"}, `${b.c.tp}/${b.c.tp + b.c.fn}`), h("div", {class: "l"}, "defects caught")),
        h("div", {}, h("div", {class: "v"}, `${b.c.fp}/${b.c.fp + b.c.tn}`), h("div", {class: "l"}, "good rejected"))));
    const notes = ds.notes.length ? collapsible("Findings", h("ul", {class: "small", style: "margin:0;padding-left:18px"}, ds.notes.map(n => h("li", {style: "margin:3px 0"}, n))), true) : null;
    const items = ds.evaluators.map(e => { const c = score(ds, e, lang); return {cloud: e.cloud, label: evLabel(e), value: c.agreement, text: `${pct(c.agreement)}  ·  ${c.tp}/${c.tp + c.fn} caught · ${c.fp} rejected`,
      tip: [{color: CLOUD[e.cloud].color, text: `${CLOUD[e.cloud].name} · ${e.metric}`}, {text: `${e.kind}, pass ≥ ${e.threshold}`}, {text: `agreement ${pct(c.agreement)} of ${c.n}`}, {text: `defects caught ${c.tp}/${c.tp + c.fn}`}, {text: `good rejected ${c.fp}/${c.fp + c.tn}`}, c.err ? {text: `errors ${c.err}`} : {text: "no errors"}]}; });
    const left = h("div", {class: "col"}, h("h3", {}, "Agreement with the answer key, every evaluator"), evalBars(items));
    const tbl = h("table", {}, h("tr", {}, h("th", {}, "Cloud"), h("th", {}, "Evaluator"), h("th", {}, "Kind"), h("th", {class: "num"}, "Agreement"), h("th", {class: "num"}, "Defects caught"), h("th", {class: "num"}, "Good rejected"), h("th", {class: "num"}, "Errors")));
    ds.evaluators.forEach(e => { const c = score(ds, e, lang); tbl.append(h("tr", {}, h("td", {}, cloudTag(e.cloud)), h("td", {}, e.metric), h("td", {class: "small muted"}, e.kind), h("td", {class: "num"}, pct(c.agreement)), h("td", {class: "num"}, `${c.tp}/${c.tp + c.fn}`), h("td", {class: "num"}, `${c.fp}/${c.fp + c.tn}`), h("td", {class: "num"}, c.err))); });
    left.append(collapsible("Table view", tbl, false));
    // defect types x evaluators
    const types = [...new Set(ds.rows.filter(r => r.expected === "fail" && inLang(r, lang)).map(r => r.defect))];
    const dt = h("table", {}, h("tr", {}, h("th", {}, "Evaluator"), ...types.map(t => h("th", {class: "num"}, t))));
    ds.evaluators.forEach(e => dt.append(h("tr", {}, h("td", {style: "white-space:nowrap"}, h("span", {class: "key", style: `background:${CLOUD[e.cloud].color};margin-right:6px`}), evLabel(e)),
      ...types.map(t => { const rs = ds.rows.filter(r => r.defect === t && inLang(r, lang)); const caught = rs.filter(r => verdictOf(r, e) === "fail").length;
        return h("td", {class: "num"}, h("span", {class: caught === rs.length ? "pill-ok" : "pill-bad"}, `${caught}/${rs.length}`)); }))));
    const right = h("div", {class: "col", style: "max-width:460px"}, h("h3", {}, "Defects caught by type"), h("div", {style: "overflow-x:auto"}, dt));
    body.replaceChildren(...[h("div", {class: "twocol"}, head("aws", ba), head("gcp", bg)), notes, h("div", {class: "row"}, left, right)].filter(Boolean));
  }
  render();
}

function explainBlock(r, e) {
  const s = r.scores[evKey(e)] || {};
  return h("div", {style: "margin:6px 0"}, h("div", {}, cloudTag(e.cloud), " ", h("b", {}, e.metric), ` = ${s.error ? "error" : f2(s.value)} `, verdictBadge(verdictOf(r, e))),
    s.error ? code(s.error) : null, s.text ? h("p", {class: "small", style: "margin:4px 0"}, s.text) : null,
    s.rubrics?.length ? h("ul", {class: "small", style: "margin:4px 0;padding-left:18px"}, s.rubrics.map(x => h("li", {}, x.verdict ? "✓ " : "✗ ", x.evaluated_rubric?.content?.property?.description || "", x.verdict ? null : h("span", {class: "muted"}, " — " + (x.reasoning || ""))))) : null);
}

function buildCases(el, ds) {
  header(el, ds, "2 / 3 case by case");
  const ba = bestOf(ds, "aws").e, bg = bestOf(ds, "gcp").e;
  const detail = h("div", {});
  function open(r) {
    detail.replaceChildren(h("div", {class: "tile", style: "background:var(--surface-1);border:1px solid var(--line)"},
      h("div", {class: "row", style: "align-items:center;gap:10px"}, h("b", {}, `#${r.line} ${r.id}`), h("span", {class: "muted small"}, r.lang), h("span", {class: "small"}, "answer key: "), verdictBadge(r.expected), r.defect ? h("span", {class: "small muted"}, "defect: " + r.defect) : null),
      h("div", {class: "twocol", style: "margin-top:6px"},
        h("div", {}, h("h3", {}, "Prompt"), code(r.prompt ?? "–"), h("h3", {}, "Reference"), code(r.reference ?? "–"), h("h3", {}, "Response scored by both"), code(r.response ?? "–")),
        h("div", {}, h("h3", {}, "What each evaluator said"), ds.evaluators.map(e => explainBlock(r, e))))));
    detail.scrollIntoView({behavior: "smooth", block: "nearest"});
  }
  // verdict grid
  const grid = h("table", {class: "vgrid"});
  const awsE = ds.evaluators.filter(e => e.cloud === "aws"), gcpE = ds.evaluators.filter(e => e.cloud === "gcp");
  grid.append(h("tr", {}, h("th", {}, "Case"), h("th", {class: "rot"}, h("div", {}, "answer key")), h("td", {class: "sep"}),
    ...awsE.map(e => h("th", {class: "rot", title: e.metric}, h("div", {}, h("span", {class: "key", style: `background:${CLOUD.aws.color};margin-right:4px`}), evLabel(e)))), h("td", {class: "sep"}),
    ...gcpE.map(e => h("th", {class: "rot", title: e.metric}, h("div", {}, h("span", {class: "key", style: `background:${CLOUD.gcp.color};margin-right:4px`}), evLabel(e))))));
  let filter = "all";
  const cell = (r, e) => { const v = verdictOf(r, e); const wrong = v != null && v !== r.expected;
    const c = h("div", {class: "vc " + (v == null ? "err" : wrong ? "wrong" : "ok"), tabindex: 0, role: "button", "aria-label": `${r.id} ${e.metric}: ${v ?? "error"}${wrong ? ", disagrees with key" : ""}`}, v == null ? "!" : v === "pass" ? "✓" : "✗");
    c.addEventListener("pointermove", ev => showTip(ev, [{text: `${r.id} · ${e.cloud.toUpperCase()} ${e.metric}`}, {text: `score ${f2(r.scores[evKey(e)]?.value)} → ${v ?? "error"}`}, {text: wrong ? "disagrees with the answer key" : "agrees with the answer key"}]));
    c.addEventListener("pointerleave", hideTip); c.onclick = () => open(r); c.onkeydown = ev => { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); open(r); } };
    return h("td", {}, c); };
  const body = [];
  function draw() {
    body.forEach(x => x.remove()); body.length = 0;
    ds.rows.filter(r => filter === "all" || (filter === "defect" && r.expected === "fail") || (filter === "split" && verdictOf(r, ba) !== verdictOf(r, bg)) || (filter === "anywrong" && ds.evaluators.some(e => { const v = verdictOf(r, e); return v != null && v !== r.expected; })))
      .forEach(r => { const tr = h("tr", {}, h("td", {class: "lab"}, `${r.line}. ${r.id}`, r.defect ? h("span", {class: "muted"}, " · " + r.defect) : null),
        h("td", {}, h("div", {class: "vc", style: "cursor:default"}, r.expected === "pass" ? "✓" : "✗")), h("td", {class: "sep"}), ...awsE.map(e => cell(r, e)), h("td", {class: "sep"}), ...gcpE.map(e => cell(r, e)));
        body.push(tr); grid.append(tr); });
  }
  draw();
  el.append(h("p", {class: "sub"}, "Each cell is one evaluator's verdict on one case: ✓ pass, ✗ fail, ! error. A red cell disagrees with the answer key. Click a cell to read the response and what every evaluator said about it."),
    h("div", {class: "toolbar"}, h("span", {class: "muted small"}, "Show"), seg("Filter", [["all", "All 30 cases"], ["anywrong", "Any evaluator ≠ key"], ["split", `Best of each cloud disagree (${evLabel(ba)} vs ${evLabel(bg)})`], ["defect", "Planted defects"]], filter, k => { filter = k; draw(); })),
    h("div", {class: "row", style: "align-items:flex-start"}, h("div", {style: "flex:0 0 auto;max-height:520px;overflow-y:auto;overflow-x:hidden;padding-right:84px"}, grid), h("div", {class: "col"}, detail)));
  const first = ds.rows.find(r => ds.evaluators.some(e => { const v = verdictOf(r, e); return v != null && v !== r.expected; })) || ds.rows[0];
  open(first);
}

function buildSetup(el, ds) {
  header(el, ds, "3 / 3 how each cloud was called");
  const rowsT = [
    ["Service", "Bedrock Model Evaluation, automated job (LLM-as-a-judge)", "Gen AI evaluation service, client.evals.evaluate()"],
    ["Judge model", ds.aws.judge, "service default (not named, not recorded)"],
    ["Judge prompt", "written by us: csp_verdict with criteria per use case, plus AWS built-in metric prompts", "Google predefined; rubric metrics generate rubrics per case"],
    ["Input", "JSON Lines in S3: prompt, referenceResponse, modelResponses", "DataFrame rows: prompt, response, reference (context for RAG)"],
    ["Wall-clock time", ds.aws.seconds != null ? `${ds.aws.seconds} s (job created → finished)` : "–", ds.gcp.seconds != null ? `${ds.gcp.seconds} s (evaluate() call)` : "–"],
    ["Output", "one JSON line per case in S3: score + explanation per metric", "per case: score, explanation or rubric verdicts, error"],
  ];
  const t = h("table", {}, h("tr", {}, h("th", {}), h("th", {}, cloudTag("aws")), h("th", {}, cloudTag("gcp"))));
  rowsT.forEach(([a, b, c]) => t.append(h("tr", {}, h("td", {}, h("b", {}, a)), h("td", {class: "small"}, b), h("td", {class: "small"}, c))));
  el.append(t, h("div", {class: "twocol", style: "margin-top:10px"},
    h("div", {}, h("div", {class: "cloudhead"}, cloudTag("aws")),
      collapsible("Judge prompt: csp_verdict (custom metric instructions)", code(ds.aws.judge_prompt), false),
      collapsible(`Request: CreateEvaluationJob (${ds.aws.job})`, code(ds.aws.request), false),
      collapsible("One record sent (line 1)", code(ds.aws.sample_input), false),
      collapsible("Response record for line 1", code(ds.aws.sample_output), false)),
    h("div", {}, h("div", {class: "cloudhead"}, cloudTag("gcp")),
      collapsible("Metric configuration (from run_gcp_offline_eval.py)", code(`metrics = [\n    ${ds.gcp.metric_code.join(",\n    ")},\n]`), false),
      collapsible("One row sent (line 1)", code(ds.gcp.sample_input), false),
      collapsible("Response for line 1", code(ds.gcp.sample_output), false),
      collapsible("summary_metrics", code(ds.gcp.summary_metrics), false))));
}

/*__NAV__*/
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
