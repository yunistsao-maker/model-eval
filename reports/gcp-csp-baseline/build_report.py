"""Build the interactive HTML slide report for the Google Cloud run on benchmarks/csp-baseline.

Input:  benchmarks/csp-baseline/results/gcp/*.results.json   (written by scripts/run_gcp_offline_eval.py)
        benchmarks/csp-baseline/datasets/*/gcp/byoi.jsonl    (the rows that were sent, joined by line number)
Output: report.html next to this file (self-contained).

Styling, chart and DOM helpers are taken from ../bedrock-csp-baseline/build_report.py so both decks look the same.

Usage: python build_report.py
"""
import importlib.util, json, pathlib, re

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
DATA = ROOT / "benchmarks" / "csp-baseline" / "datasets"
RES = ROOT / "benchmarks" / "csp-baseline" / "results" / "gcp"
SCRIPT = ROOT / "scripts" / "run_gcp_offline_eval.py"

THRESHOLD = 1.0  # the same pass rule as results/gcp/report.md: a case passes a metric only at score 1.0

METRIC_DEFS = {
    "exact_match": ("Computation-based", "1 when the response is exactly the reference string, otherwise 0. No judge model involved."),
    "final_response_match_v4": ("Model-based (judge)", "Does the final response match the reference answer? The judge returns 1 for a match and 0 otherwise, with an explanation."),
    "general_quality_v2": ("Model-based, adaptive rubrics", "The judge writes rubrics for this prompt (language, length, content, format) and checks each one. Score = share of rubrics passed."),
    "instruction_following_v2": ("Model-based, adaptive rubrics", "Rubrics derived from the explicit instructions in the prompt, each checked by the judge. Score = share of rubrics passed."),
    "grounding_v3": ("Model-based", "Is every claim in the response supported by the context column (the retrieved passages)? Score = share of supported claims."),
    "final_response_quality_v2": ("Model-based, adaptive rubrics, agent", "Rubrics for the agent's final answer, written with the agent description and tool declarations (gcp_agent_info.json)."),
    "tool_use_quality_v2": ("Model-based, adaptive rubrics, agent", "Rubrics for the tool calls in intermediate_events. Fails with an error when the trace has no tool call."),
}

DERIVED = [
    ("Pass", f"score ≥ {THRESHOLD:g}. Google's scores are 0–1; the rubric metrics only reach 1.0 when every rubric passes."),
    ("Agreement with answer key", "(defects failed + good responses passed) ÷ scored cases, per metric."),
    ("Defects caught", "controlled responses with a planted defect that the metric failed ÷ all planted defects."),
    ("Good responses rejected", "controlled responses without a defect that the metric failed ÷ all good responses."),
    ("Errors", "cases where the service returned an error instead of a score; left out of the figures above."),
]

NOTES = {
    "01-classification-binary": ["Both metrics agree with the answer key on all 30 cases. exact_match needs no judge, so it is the cheaper choice for a label task."],
    "02-classification-multiclass": ["Both metrics agree with the answer key on all 30 cases."],
    "03-extraction-structured": ["final_response_match and instruction_following both catch all 9 extraction defects with no false rejects."],
    "04-qa-closed": ["Both metrics catch all 9 wrong answers with no false rejects."],
    "05-qa-open": ["Every defect is caught by both metrics, but general_quality rejects 10 of 18 good responses. Its generated rubrics include “exactly two to three sentences”, and one-sentence answers fail that rubric.",
                   "final_response_match is the better pass/fail signal here: 2 good responses rejected."],
    "06-translation": ["All three metrics catch all 9 translation defects, including the Simplified Chinese one, with no false rejects."],
    "07-summarization": ["final_response_match and general_quality catch all 12 defects. instruction_following misses one omission."],
    "08-generation-open": ["All defects are caught by all three metrics. final_response_match and instruction_following each reject one good response."],
    "09-rag": ["grounding misses both incomplete answers: an incomplete answer is still fully supported by the passages, so grounding alone cannot see it.",
               "final_response_match catches all 9 defects with no false rejects."],
    "10-agent": ["No metric catches every agent defect. extra_call is missed by all three, and wrong_order only by final_response_match.",
                 "tool_use_quality catches 2 of 8 defects. It errors on ag-13 (no tool call in the trace), so the no_tool_call defect has no score.",
                 "Compare with the Bedrock deck, where AgentCore TrajectoryExactOrderMatch catches wrong_order and extra_call."],
}


def bedrock_template():
    spec = importlib.util.spec_from_file_location("bedrock_report", HERE.parent / "bedrock-csp-baseline" / "build_report.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.TEMPLATE


def between(text, start, end):
    i = text.index(start)
    j = text.index(end, i)
    return text[i:j]


def config_from_script():
    """Project, location and the per-dataset metric list, read from the runner script."""
    src = SCRIPT.read_text(encoding="utf-8")
    project = re.search(r"--project\s+(\S+)", src)
    location = re.search(r"--location\s+(\S+)", src)
    body = between(src, "mapping: dict[str, list[Any]] = {", "return mapping[dataset_name]")
    blocks = {}
    for m in re.finditer(r'"(\d\d-[a-z-]+)":\s*\[(.*?)\]', body, re.S):
        blocks[m.group(1)] = [l.strip().rstrip(",") for l in m.group(2).strip().splitlines() if l.strip()]
    call = between(src, "    config = types.EvaluateMethodConfig(", "    elapsed =")
    return {"project": project.group(1) if project else None, "location": location.group(1) if location else None,
            "metric_code": blocks, "evaluate_call": call.rstrip()}


def main():
    cfg = config_from_script()
    payload = {"metric_defs": METRIC_DEFS, "derived": DERIVED, "threshold": THRESHOLD, "config": cfg, "datasets": []}
    for d in sorted(p for p in DATA.iterdir() if p.is_dir()):
        ds = d.name
        f = RES / f"{ds}.results.json"
        if not f.exists():
            continue
        res = json.loads(f.read_text(encoding="utf-8"))
        sent = [json.loads(l) for l in open(d / "gcp" / "byoi.jsonl", encoding="utf-8") if l.strip()]
        spec = (d / "taskspec.yaml").read_text(encoding="utf-8")
        title = re.search(r'^title:\s*"?(.*?)"?\s*$', spec, re.M).group(1)
        task = re.search(r"^task:\s*(\S+)", spec, re.M).group(1)
        rows = []
        for c in res["cases"]:
            row = sent[c["line"] - 1]
            rows.append({"line": c["line"], "id": c["id"], "lang": c["lang"], "expected": c["expected_verdict"], "defect": c["defect"],
                         "prompt": row.get("prompt"), "reference": row.get("reference"), "response": row.get("response"),
                         "context": row.get("context"), "trajectory": row.get("predicted_trajectory"),
                         "reference_trajectory": row.get("reference_trajectory"),
                         "scores": {m: {"value": v.get("score"), "explanation": v.get("explanation") or "",
                                        "rubrics": v.get("rubric_verdicts") or [], "error": v.get("error_message")}
                                    for m, v in c["metrics"].items()}})
        metrics = [s["metric_name"] for s in res["summary_metrics"]]
        payload["datasets"].append({"ds": ds, "title": title, "task": task, "metrics": metrics, "rows": rows,
                                    "summary_metrics": res["summary_metrics"], "elapsed_sec": res.get("elapsed_sec"),
                                    "sample_sent": sent[0], "sample_result": res["cases"][0],
                                    "metric_code": cfg["metric_code"].get(ds, []), "notes": NOTES.get(ds, [])})
    tpl = bedrock_template()
    style = between(tpl, "<style>", "</style>") + "</style>"
    helpers = between(tpl, "// ---------- tiny DOM helper", "// ---------- slide registry ----------")
    helpers = re.sub(r"const SERIES = \[.*?\];", 'const SERIES = [{key: "good", name: "Good responses (key: pass)", color: "var(--series-1)"},\n'
                     '                {key: "defect", name: "Responses with a planted defect", color: "var(--series-2)"}];', helpers, flags=re.S)
    nav = between(tpl, "// ---------- navigation ----------", "</script>")
    html = (PAGE.replace("/*__STYLE__*/", style).replace("/*__HELPERS__*/", helpers).replace("/*__NAV__*/", nav)
            .replace("/*__DATA__*/null", json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")))
    (HERE / "report.html").write_text(html, encoding="utf-8")
    print("wrote", HERE / "report.html", f"{len(html) / 1e6:.1f} MB")


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Google Cloud Gen AI evaluation · csp-baseline</title>
/*__STYLE__*/
</head>
<body>
<div id="deck"></div>
<div id="nav">
  <button class="btn" id="prev" aria-label="Previous slide">◀</button>
  <button class="btn" id="next" aria-label="Next slide">▶</button>
  <span id="counter"></span>
  <select id="jump" aria-label="Jump to slide"></select>
  <span class="spacer"></span>
  <span class="muted small">Keys: <span class="kbd">←</span> <span class="kbd">→</span> · click rows and ▸ sections to expand</span>
  <button class="btn" id="theme" aria-label="Toggle dark mode">◐ Theme</button>
</div>
<div id="tip" role="tooltip"></div>
<script id="data" type="application/json">/*__DATA__*/null</script>
<script>
"use strict";
const D = JSON.parse(document.getElementById("data").textContent);
const deck = document.getElementById("deck");
const slides = [];
const TH = D.threshold;
const pct = v => v == null ? "–" : (Math.round(v * 1000) / 10) + "%";
const f2 = v => v == null ? "–" : (Math.round(v * 100) / 100).toFixed(2);
const short = m => m;

/*__HELPERS__*/

function addSlide(title, build) {
  const el = h("section", {class: "slide", "aria-label": title});
  slides.push({title, el, build, built: false});
  deck.append(el);
}
function tile(v, l, d) { return h("div", {class: "tile"}, h("div", {class: "v", style: v.length > 14 ? "font-size:17px;word-break:break-all" : ""}, v), h("div", {class: "l"}, l), d ? h("div", {class: "d"}, d) : null); }
const inLang = (r, lang) => lang === "all" || r.lang === lang;

// confusion counts of one metric against the answer key
function ak(ds, metric, lang) {
  const c = {tp: 0, fn: 0, tn: 0, fp: 0, err: 0};
  ds.rows.filter(r => inLang(r, lang)).forEach(r => {
    const s = r.scores[metric];
    if (!s || s.value == null) { c.err++; return; }
    const judged = s.value >= TH ? "pass" : "fail";
    if (r.expected === "fail") c[judged === "fail" ? "tp" : "fn"]++; else c[judged === "pass" ? "tn" : "fp"]++;
  });
  c.n = c.tp + c.fn + c.tn + c.fp;
  c.agreement = c.n ? (c.tp + c.tn) / c.n : null;
  return c;
}
function meanOf(ds, metric, lang, which) {
  const v = ds.rows.filter(r => inLang(r, lang) && (which === "good" ? r.expected === "pass" : r.expected === "fail"))
    .map(r => r.scores[metric]?.value).filter(x => x != null);
  return v.length ? v.reduce((a, b) => a + b, 0) / v.length : null;
}
function best(ds) {
  // the metric with the highest agreement with the key (ties: fewer false rejects, then listed order)
  return [...ds.metrics].sort((a, b) => { const x = ak(ds, a, "all"), y = ak(ds, b, "all"); return (y.agreement ?? -1) - (x.agreement ?? -1) || x.fp - y.fp; })[0];
}

// ======================= Slide: title =======================
addSlide("Title", el => {
  const nScored = D.datasets.reduce((a, d) => a + d.rows.length, 0);
  el.append(
    h("div", {class: "kicker"}, "Google Cloud Gen AI evaluation service · bring your own inference"),
    h("h1", {}, "csp-baseline: ten use cases evaluated on Google Cloud"),
    h("p", {class: "sub"}, "Ten datasets of 30 cases each (lines 1–20 Traditional Chinese, 21–30 English), scored offline with client.evals.evaluate(). Each use case gets three slides: results, the metrics and the rubrics the judge wrote, and the request/response with a case explorer. Same layout as the Amazon Bedrock deck."),
    h("div", {class: "tiles"},
      tile("controlled-responses-v1", "Responses scored", "hand-written, about a third with one planted defect; no model generated them"),
      tile("service default", "Judge model", "not set in run_gcp_offline_eval.py and not recorded in the results"),
      tile(String(nScored), "Cases scored", `${D.datasets.length} datasets, ${D.datasets.reduce((a, d) => a + d.metrics.length, 0)} metric runs`),
      tile(D.config.location || "–", "Location", `project ${D.config.project || "–"}`)),
    h("h3", {}, "What was evaluated"),
    h("table", {}, h("tr", {}, h("th", {}, "Run"), h("th", {}, "Input file"), h("th", {}, "What it tells you")),
      h("tr", {}, h("td", {}, "Controlled responses"), h("td", {}, "datasets/*/gcp/byoi.jsonl (prompt, response, reference; context for RAG; intermediate_events for the agent)"),
        h("td", {}, "Whether each Google metric fails the planted defects and passes the good responses. Scored by Google's predefined metrics; the answer key gives the right verdict."))),
    h("p", {class: "muted small", style: "margin-top:14px"}, "Source: benchmarks/csp-baseline/results/gcp/ and scripts/run_gcp_offline_eval.py (PR #13). This deck re-reads those files; nothing was re-run. There is no generated-answer run, so unlike the Bedrock deck there is no model-quality figure."));
});

// ======================= Slide: method & metric definitions =======================
addSlide("Method and metric definitions", el => {
  const used = new Set(D.datasets.flatMap(d => d.metrics));
  const t = h("table", {}, h("tr", {}, h("th", {}, "Metric"), h("th", {}, "Kind"), h("th", {}, "Definition"), h("th", {}, "Used in")));
  for (const [k, [kind, def]] of Object.entries(D.metric_defs)) if (used.has(k))
    t.append(h("tr", {}, h("td", {}, h("b", {}, k)), h("td", {class: "muted"}, kind), h("td", {}, def),
      h("td", {class: "small muted"}, D.datasets.filter(d => d.metrics.includes(k)).map(d => d.ds.slice(0, 2)).join(", "))));
  const t2 = h("table", {}, h("tr", {}, h("th", {}, "Report figure"), h("th", {}, "How it is computed")));
  D.derived.forEach(([a, b]) => t2.append(h("tr", {}, h("td", {}, h("b", {}, a)), h("td", {}, b))));
  el.append(h("div", {class: "kicker"}, "How to read this report"), h("h2", {}, "Method and metric definitions"),
    h("p", {class: "sub"}, "Google's predefined metrics come with their own judge prompts, which are not shown to the caller. For the rubric metrics the per-case rubrics and verdicts are returned, and the next slides show them. Definitions here are summaries."),
    collapsible("Metrics used (Google Cloud predefined)", t, true),
    collapsible("Figures derived for this report", t2, false),
    collapsible("Pipeline", h("ol", {class: "small"},
      h("li", {}, "run_gcp_offline_eval.py loads datasets/<ds>/gcp/byoi.jsonl into a DataFrame (one row per case)."),
      h("li", {}, "It calls client.evals.evaluate(dataset, metrics) with the metric list for that dataset; 10-agent also passes agent_info from gcp_agent_info.json."),
      h("li", {}, "The service scores every row and returns a score, an explanation or rubric verdicts, or an error, per case and metric."),
      h("li", {}, "The script writes results/gcp/<ds>.results.json; this deck joins them to the input rows by line number and to the answer key.")), false));
});

// ======================= Slide: summary =======================
addSlide("Summary across use cases", el => {
  const t = h("table", {}, h("tr", {}, h("th", {}, "Use case"), h("th", {}, "Metric"), h("th", {class: "num"}, "Agreement with key"),
    h("th", {class: "num"}, "Defects caught"), h("th", {class: "num"}, "Good rejected"), h("th", {class: "num"}, "Errors")));
  D.datasets.forEach(ds => {
    const b = best(ds);
    ds.metrics.forEach((m, i) => {
      const c = ak(ds, m, "all");
      const bar = v => v == null ? "–" : h("span", {}, h("span", {class: "inline-bar", style: `width:${Math.round(v * 70)}px;background:var(--series-1)`}), pct(v));
      t.append(h("tr", {class: "click", onclick: () => go(ds._first), title: "Open this use case"},
        i === 0 ? h("td", {rowspan: ds.metrics.length}, h("b", {}, ds.ds), h("div", {class: "muted small"}, ds.title)) : null,
        h("td", {}, m, m === b ? h("span", {class: "muted small"}, "  ★ best") : null),
        h("td", {class: "num"}, bar(c.agreement)), h("td", {class: "num"}, `${c.tp} / ${c.tp + c.fn}`), h("td", {class: "num"}, `${c.fp} / ${c.fp + c.tn}`),
        h("td", {class: "num"}, c.err ? h("span", {class: "pill-bad"}, String(c.err)) : "0")));
    });
  });
  el.append(h("div", {class: "kicker"}, "Overview"), h("h2", {}, "Summary across the ten use cases"),
    h("p", {class: "sub"}, `Each Google metric compared with the answer key (pass = score ≥ ${TH}). ★ marks the metric that agrees best with the key. Click a row to open that use case. With 30 cases per dataset, a difference of one or two cases is within noise.`), t);
});

// ======================= Per use case =======================
D.datasets.forEach(ds => {
  ds._first = slides.length;
  addSlide(`${ds.ds} · results`, el => buildResults(el, ds));
  addSlide(`${ds.ds} · metrics & rubrics`, el => buildPrompt(el, ds));
  addSlide(`${ds.ds} · request/response & cases`, el => buildTrace(el, ds));
});
function header(el, ds, part) {
  el.append(h("div", {class: "kicker"}, `${ds.ds} · ${ds.task} · ${part} · Google Cloud`), h("h2", {}, ds.title));
}
function segButtons(label, opts, cur, onPick) {
  const seg = h("div", {class: "seg", role: "group", "aria-label": label});
  opts.forEach(([k, l]) => seg.append(h("button", {"aria-pressed": k === cur ? "true" : "false", onclick: ev => {
    [...seg.children].forEach(b => b.setAttribute("aria-pressed", "false")); ev.currentTarget.setAttribute("aria-pressed", "true"); onPick(k); }}, l)));
  return seg;
}

function buildResults(el, ds) {
  header(el, ds, "1 / 3 results");
  let lang = "all", metric = best(ds);
  const body = h("div", {});
  el.append(h("div", {class: "toolbar"},
    h("span", {class: "muted small"}, "Language"), segButtons("Language", [["all", "All 30"], ["zh-TW", "zh-TW (20)"], ["en", "English (10)"]], lang, k => { lang = k; render(); }),
    h("span", {class: "muted small", style: "margin-left:12px"}, "Metric for tiles"), segButtons("Metric", ds.metrics.map(m => [m, m]), metric, k => { metric = k; render(); })), body);
  function render() {
    const c = ak(ds, metric, lang);
    const tiles = h("div", {class: "tiles"},
      tile(pct(c.agreement), `Agreement with answer key · ${metric}`, `${c.tp + c.tn} of ${c.n} scored cases`),
      tile(`${c.tp} / ${c.tp + c.fn}`, "Planted defects caught", c.tp + c.fn ? pct(c.tp / (c.tp + c.fn)) + " recall" : ""),
      tile(`${c.fp} / ${c.fp + c.tn}`, "Good responses rejected", c.fp + c.tn ? pct(c.fp / (c.fp + c.tn)) + " false-reject rate" : ""),
      tile(String(c.err), "Errors (no score)", c.err ? "see the case explorer" : "every case scored"));
    const notes = ds.notes.length ? collapsible("Findings", h("ul", {class: "small", style: "margin:0;padding-left:18px"}, ds.notes.map(n => h("li", {style: "margin:3px 0"}, n))), true) : null;
    const groups = ds.metrics.map(m => ({label: m, values: {good: meanOf(ds, m, lang, "good"), defect: meanOf(ds, m, lang, "defect")}}));
    const left = h("div", {class: "col"}, h("h3", {}, "Mean score per metric (0–1): good vs defective responses"), barChart(groups, ["good", "defect"]),
      h("p", {class: "small muted"}, "A useful metric scores good responses near 1 and defective ones low; a small gap means it barely separates them."));
    const tbl = h("table", {}, h("tr", {}, h("th", {}, "Metric"), h("th", {class: "num"}, "Agreement"), h("th", {class: "num"}, "Defects caught"), h("th", {class: "num"}, "Good rejected"), h("th", {class: "num"}, "Errors")));
    ds.metrics.forEach(m => { const x = ak(ds, m, lang); tbl.append(h("tr", {}, h("td", {}, m), h("td", {class: "num"}, pct(x.agreement)), h("td", {class: "num"}, `${x.tp} / ${x.tp + x.fn}`), h("td", {class: "num"}, `${x.fp} / ${x.fp + x.tn}`), h("td", {class: "num"}, x.err))); });
    left.append(collapsible("Table view: every metric against the answer key", tbl, false));
    const right = h("div", {class: "col", style: "max-width:560px"}, h("h3", {}, `${metric} vs answer key`),
      h("div", {class: "cm"},
        h("div", {class: "h"}), h("div", {class: "h"}, "Metric: fail"), h("div", {class: "h"}, "Metric: pass"),
        h("div", {class: "h", style: "text-align:right"}, "Key: defect"), h("div", {class: "ok"}, h("b", {}, c.tp), "caught"), h("div", {class: "bad"}, h("b", {}, c.fn), "missed"),
        h("div", {class: "h", style: "text-align:right"}, "Key: good"), h("div", {class: "bad"}, h("b", {}, c.fp), "wrongly rejected"), h("div", {class: "ok"}, h("b", {}, c.tn), "passed")));
    const dt = h("table", {}, h("tr", {}, h("th", {}, "Defect type"), ...ds.metrics.map(m => h("th", {class: "num"}, m.replace(/_v\d+$/, "")))));
    const types = [...new Set(ds.rows.filter(r => r.expected === "fail" && inLang(r, lang)).map(r => r.defect))];
    types.forEach(t => dt.append(h("tr", {}, h("td", {}, t), ...ds.metrics.map(m => {
      const rs = ds.rows.filter(r => r.defect === t && inLang(r, lang));
      const caught = rs.filter(r => r.scores[m]?.value != null && r.scores[m].value < TH).length;
      const err = rs.filter(r => r.scores[m]?.value == null).length;
      return h("td", {class: "num"}, h("span", {class: caught === rs.length ? "pill-ok" : "pill-bad"}, `${caught} / ${rs.length}`), err ? h("span", {class: "muted small"}, ` (${err} err)`) : null);
    }))));
    right.append(collapsible("Defects caught by type, every metric", dt, true));
    body.replaceChildren(...[tiles, notes, h("div", {class: "row"}, left, right)].filter(Boolean));
  }
  render();
}

function rubricTable(rubrics) {
  if (!rubrics?.length) return h("p", {class: "small muted"}, "No rubrics returned for this metric.");
  const t = h("table", {}, h("tr", {}, h("th", {}, "Rubric written by the judge"), h("th", {}, "Type"), h("th", {}, "Importance"), h("th", {}, "Verdict"), h("th", {}, "Reasoning")));
  rubrics.forEach(r => t.append(h("tr", {}, h("td", {class: "small"}, r.evaluated_rubric?.content?.property?.description || JSON.stringify(r.evaluated_rubric?.content || {})),
    h("td", {class: "small muted"}, r.evaluated_rubric?.type || ""), h("td", {class: "small muted"}, r.evaluated_rubric?.importance || ""),
    h("td", {}, r.verdict ? h("span", {class: "badge pass"}, "✓ yes") : h("span", {class: "badge fail"}, "✗ no")), h("td", {class: "small"}, r.reasoning || ""))));
  return t;
}

function buildPrompt(el, ds) {
  header(el, ds, "2 / 3 metrics & rubrics");
  const sample = ds.rows[0];
  const mt = h("table", {}, h("tr", {}, h("th", {}, "Metric"), h("th", {}, "Definition"), h("th", {}, "Pass rule"), h("th", {}, "Observed values")));
  ds.metrics.forEach(m => {
    const def = D.metric_defs[m] || ["", ""];
    const vals = [...new Set(ds.rows.map(r => r.scores[m]?.value).filter(v => v != null).map(v => Math.round(v * 1e4) / 1e4))].sort((a, b) => a - b);
    mt.append(h("tr", {}, h("td", {}, h("b", {}, m), h("div", {class: "muted small"}, def[0])), h("td", {class: "small"}, def[1]), h("td", {class: "small muted"}, `pass = ${TH}`), h("td", {class: "small"}, vals.join(" · ") || "–")));
  });
  const rubricMetrics = ds.metrics.filter(m => ds.rows.some(r => r.scores[m]?.rubrics?.length));
  let pickCase = 0;
  const rubricBox = h("div", {});
  const caseSel = h("select", {"aria-label": "Case", style: "font:inherit;font-size:13px;padding:3px 6px;border-radius:6px;border:1px solid var(--line);background:var(--surface-1);color:var(--text-primary)"},
    ds.rows.map((r, i) => h("option", {value: i}, `${r.line}. ${r.id}${r.defect ? " · defect: " + r.defect : ""}`)));
  caseSel.onchange = () => { pickCase = +caseSel.value; drawRubrics(); };
  function drawRubrics() {
    const r = ds.rows[pickCase];
    rubricBox.replaceChildren(...rubricMetrics.map(m => collapsible(`${m} = ${f2(r.scores[m]?.value)} · ${r.scores[m]?.rubrics?.length || 0} rubrics`, rubricTable(r.scores[m]?.rubrics), true)),
      ...ds.metrics.filter(m => !rubricMetrics.includes(m) && r.scores[m]?.explanation).map(m => collapsible(`${m} = ${f2(r.scores[m]?.value)} · judge explanation`, code(r.scores[m].explanation), true)));
  }
  drawRubrics();
  el.append(tabs([
    {label: "Judge criteria (rubrics)", body: h("div", {},
      h("p", {class: "small muted"}, "Google does not expose the judge prompt of its predefined metrics. What it returns instead: for rubric metrics, the rubrics the judge wrote for this case and a verdict on each; for the others, an explanation. Pick a case:"),
      h("div", {class: "toolbar"}, caseSel), rubricBox)},
    {label: "Metric configuration", body: h("div", {},
      h("p", {class: "small muted"}, "The metric list for this dataset in scripts/run_gcp_offline_eval.py. No judge model is passed, so the service's default judge is used."),
      code(`metrics = [\n    ${ds.metric_code.join(",\n    ")},\n]`), h("h3", {}, "Metric definitions"), mt)},
    {label: "Task prompt (model input)", body: h("div", {},
      h("p", {class: "small muted"}, `Line 1 (${sample.id}) as sent: the prompt the response was written for, and the reference answer.`),
      h("h3", {}, "Prompt"), code(sample.prompt ?? "–"), h("h3", {}, "Reference"), code(sample.reference ?? "–"),
      sample.context ? collapsible("context (retrieved passages)", code(sample.context), false) : null,
      sample.reference_trajectory ? collapsible("reference_trajectory", code(sample.reference_trajectory), false) : null)},
  ]));
}

function buildTrace(el, ds) {
  header(el, ds, "3 / 3 request/response & cases");
  const callCode = `import pandas as pd\nimport agentplatform\nfrom agentplatform import types\n\nclient = agentplatform.Client(project="${D.config.project}", location="${D.config.location}")\ndf = pd.read_json("benchmarks/csp-baseline/datasets/${ds.ds}/gcp/byoi.jsonl", lines=True)\neval_ds = ...  # EvaluationDataset built from df, see the script\nmetrics = [\n    ${ds.metric_code.join(",\n    ")},\n]\n${D.config.evaluate_call}`;
  el.append(
    h("p", {class: "small muted"}, "Unlike Bedrock, this evaluation is an SDK call, not a job with a stored request. ① is the call as written in scripts/run_gcp_offline_eval.py, ② is line 1 of the DataFrame it sends, ③ is the service's result for that case as saved in results/gcp, ④ is the dataset summary."),
    collapsible("① Request: client.evals.evaluate() (from the runner script)", code(callCode), false),
    collapsible(`② One dataset row sent (line 1, ${ds.rows[0].id})`, code(ds.sample_sent), false),
    collapsible("③ Response for that case: scores, explanations, rubric verdicts", code(ds.sample_result), false),
    collapsible(`④ Response summary_metrics for the dataset (${ds.elapsed_sec ?? "–"} s)`, code(ds.summary_metrics), false),
    caseExplorer(ds));
}

function caseExplorer(ds) {
  let filter = "all";
  const table = h("table", {});
  const seg = segButtons("Filter cases", [["all", "All"], ["disagree", "Any metric ≠ key"], ["defect", "Planted defects"], ["error", "Errors"]], filter, k => { filter = k; draw(); });
  const wrong = r => ds.metrics.some(m => { const v = r.scores[m]?.value; return v != null && ((v >= TH) !== (r.expected === "pass")); });
  function draw() {
    table.replaceChildren(h("tr", {}, h("th", {}, "#"), h("th", {}, "Lang"), h("th", {}, "Prompt"), h("th", {}, "Key"), h("th", {}, "Defect"), ...ds.metrics.map(m => h("th", {class: "num"}, m.replace(/_v\d+$/, "")))));
    ds.rows.filter(r => filter === "all" || (filter === "disagree" && wrong(r)) || (filter === "defect" && r.expected === "fail") || (filter === "error" && ds.metrics.some(m => r.scores[m]?.error)))
      .forEach(x => {
        const tr = h("tr", {class: "click", tabindex: 0, "aria-expanded": "false"},
          h("td", {class: "num"}, x.line), h("td", {}, x.lang), h("td", {class: "small"}, ((x.prompt || "").split("\n").filter(Boolean).pop() || "").slice(0, 60)),
          h("td", {}, verdictBadge(x.expected)), h("td", {class: "small muted"}, x.defect || ""),
          ...ds.metrics.map(m => { const s = x.scores[m]; return h("td", {class: "num"}, s?.error ? h("span", {class: "badge na"}, "error") : h("span", {}, f2(s?.value), " ", badge(s?.value, TH))); }));
        let detail = null;
        const toggle = () => {
          if (detail) { detail.remove(); detail = null; tr.setAttribute("aria-expanded", "false"); return; }
          const judged = ds.metrics.map(m => { const s = x.scores[m] || {};
            return collapsible(`${m} = ${s.error ? "error" : f2(s.value)}`, h("div", {}, s.error ? code(s.error) : null, s.explanation ? h("p", {class: "small"}, s.explanation) : null, s.rubrics?.length ? rubricTable(s.rubrics) : null), false); });
          detail = h("tr", {class: "detail"}, h("td", {colspan: 5 + ds.metrics.length}, h("div", {class: "row"},
            h("div", {class: "col"}, h("h3", {}, "Prompt"), code(x.prompt ?? "–"), h("h3", {}, "Reference"), code(x.reference ?? "–"),
              x.context ? collapsible("context", code(x.context), false) : null,
              x.reference_trajectory ? collapsible("reference_trajectory", code(x.reference_trajectory), false) : null),
            h("div", {class: "col"}, h("h3", {}, "Controlled response"), code(x.response ?? "–"),
              x.trajectory ? collapsible("predicted_trajectory", code(x.trajectory), false) : null,
              h("h3", {}, "Scores, explanations and rubrics"), judged))));
          tr.after(detail); tr.setAttribute("aria-expanded", "true");
        };
        tr.addEventListener("click", toggle);
        tr.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); toggle(); } });
        table.append(tr);
      });
  }
  draw();
  return collapsible(`Case explorer: all ${ds.rows.length} cases (click a row for prompt, response, scores and rubrics)`, h("div", {}, h("div", {class: "toolbar"}, seg), table), false);
}

/*__NAV__*/
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
