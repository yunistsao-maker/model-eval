"""Build the interactive HTML slide report for the Microsoft Foundry (Azure) run on benchmarks/csp-baseline.

Input:  benchmarks/csp-baseline/results/azure/raw/*.items.json   (Foundry output items: score, pass, reason)
        benchmarks/csp-baseline/results/azure/raw/*.run.json     (run status, duration, counts, token usage)
        benchmarks/csp-baseline/datasets/*/answer_key.jsonl      (the right verdict, joined by case id)
Output: report.html next to this file (self-contained). Nothing is sent to Azure.

Styling, chart and DOM helpers are taken from ../bedrock-csp-baseline/build_report.py so all decks look the same.

Usage: python build_report.py
"""
import importlib.util, json, pathlib, re

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
DATA = ROOT / "benchmarks" / "csp-baseline" / "datasets"
RES = ROOT / "benchmarks" / "csp-baseline" / "results" / "azure"

# name: (kind, scale, summary). Summaries, not the evaluators' prompts.
METRIC_DEFS = {
    "exact_match": ("String check, no judge", "0/1", "1 when the response is exactly the reference string, otherwise 0."),
    "similarity": ("Judge", "1–5", "How close is the response in meaning to the reference answer (ground_truth)?"),
    "response_completeness": ("Judge", "1–5", "How much of the information in the reference answer does the response contain?"),
    "relevance": ("Judge", "1–5", "Does the response address the query? The reference answer is not used."),
    "coherence": ("Judge", "1–5", "Is the response logically organised and easy to follow? Does not check facts."),
    "fluency": ("Judge", "1–5", "Grammar, vocabulary and readability. Does not check facts."),
    "groundedness": ("Judge", "1–5", "Is the response supported by the context (source text or retrieved passages)?"),
    "task_adherence": ("Judge, agent", "0/1", "Did the response follow the instructions and constraints of the task?"),
    "task_completion": ("Judge, agent", "0/1", "Was the user's task completed?"),
    "intent_resolution": ("Judge, agent", "1–5", "Did the agent identify and resolve what the user wanted?"),
    "task_navigation_efficiency": ("Computation, agent", "0/1", "Do the tool calls (actions) match expected_actions?"),
    "tool_call_accuracy": ("Judge, agent", "1–5", "Are the tool calls relevant, correct and sufficient for the query?"),
    "tool_selection": ("Judge, agent", "0/1", "Were the right tools chosen, with none missing?"),
    "tool_input_accuracy": ("Judge, agent", "0/1", "Are the arguments passed to the tools correct?"),
    "tool_call_success": ("Judge, agent", "0/1", "Did the tool calls run without a technical failure?"),
    "tool_output_utilization": ("Judge, agent", "0/1", "Did the agent use the tool results correctly in its answer?"),
}

NOTES = {
    "01-classification-binary": ["Both evaluators agree with the answer key on all 30 cases. exact_match needs no judge, so it is the cheaper choice for a label task."],
    "02-classification-multiclass": ["Both evaluators agree with the answer key on all 30 cases."],
    "03-extraction-structured": ["exact_match is perfect. similarity caught 0 of 9 defects: every defective JSON scored 4, because one wrong field out of five still reads as nearly the same.",
                                 "Do not use similarity at its default threshold for structured output."],
    "04-qa-closed": ["Both evaluators catch all 9 wrong answers and reject no good response."],
    "05-qa-open": ["response_completeness is the best evaluator: 10 of 12 defects caught, nothing rejected. The two misses are incomplete answers that scored 3, which is a pass.",
                   "similarity and relevance catch all 8 factual errors but none of the 4 incomplete answers.",
                   "coherence and fluency caught nothing. They grade how the text reads, not whether it is right."],
    "06-translation": ["The weakest use case: the best evaluator, similarity, caught 3 of 9 defects.",
                       "The judge usually saw the problem but still gave a passing score. For tr-16 it wrote that “the key amount is incorrect: 1,250 was translated as 1,520” and scored 3. For tr-05 it noted Simplified instead of Traditional Chinese and scored 4.",
                       "fluency caught nothing: a wrong translation can be perfectly fluent."],
    "07-summarization": ["groundedness is the best evaluator: 10 of 12 caught, 1 good summary rejected. The two misses are omissions, which are still supported by the source.",
                         "response_completeness catches both of those omissions, so the two together catch all 12."],
    "08-generation-open": ["task_adherence is perfect: all 11 defects caught, nothing rejected. It is the only evaluator here that checks the constraints in the prompt.",
                           "The other four catch between 2 and 5 of 11."],
    "09-rag": ["groundedness is the best evaluator (7 of 9). It misses both incomplete answers, which are still supported by the passages. No other evaluator catches them either.",
               "relevance caught 1 of 9 and rejected 2 good answers (rag-18, rag-20). Both correctly say the documents do not contain the answer, and it scored that as unhelpful."],
    "10-agent": ["No single evaluator is perfect, but two together are: task_completion (7 of 9) and task_navigation_efficiency (6 of 9) catch all 9 defects between them and reject nothing.",
                 "task_adherence caught the most on its own (8 of 9) but rejected 2 good runs, because the tool result only said that an email was sent and it wanted proof of the password reset.",
                 "tool_call_success caught nothing. It checks for technical failures, and no tool call in this dataset fails technically.",
                 "ag-13 has no tool call, so five tool evaluators skipped it."],
}


def bedrock_template():
    spec = importlib.util.spec_from_file_location("bedrock_report", HERE.parent / "bedrock-csp-baseline" / "build_report.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.TEMPLATE


def between(text, start, end):
    i = text.index(start)
    return text[i:text.index(end, i)]


def seconds(iso):
    m = re.fullmatch(r"PT(?:(\d+)H)?(?:(\d+)M)?(?:([\d.]+)S)?", iso or "")
    return round(int(m[1] or 0) * 3600 + int(m[2] or 0) * 60 + float(m[3] or 0)) if m else None


def chat_text(v):
    """The agent query is a list of chat messages; show it as text."""
    if isinstance(v, list):
        return "\n\n".join(f"[{m.get('role')}]\n{m['content'] if isinstance(m.get('content'), str) else json.dumps(m.get('content'), ensure_ascii=False)}" for m in v)
    return v


def slim(item):
    """One output item without `properties`, which repeats `sample` as escaped strings."""
    return {**item, "results": [{k: v for k, v in r.items() if k != "properties"} for r in item["results"]]}


def load_dataset(ds):
    """Rows, evaluators and run metadata of one dataset. Also used by ../comparison/build_report.py."""
    items = json.loads((RES / "raw" / f"{ds}.items.json").read_text(encoding="utf-8"))
    run = json.loads((RES / "raw" / f"{ds}.run.json").read_text(encoding="utf-8"))
    by_id = {i["datasource_item"]["id"]: i for i in items}
    key = [json.loads(l) for l in open(DATA / ds / "answer_key.jsonl", encoding="utf-8")]
    assert len(by_id) == len(items) == len(key), ds
    thresholds, rows = {}, []
    for k in key:
        it = by_id[k["id"]]
        src, scores = it["datasource_item"], {}
        for r in it["results"]:
            th = r.get("threshold") or 1
            assert thresholds.setdefault(r["name"], th) == th, (ds, r["name"])
            # the deck applies score >= threshold; make sure that is what Foundry decided
            assert r.get("passed") is None or r["passed"] == (r["score"] >= th), (ds, k["id"], r["name"])
            scores[r["name"]] = {"value": r.get("score"), "explanation": r.get("reason") or "", "skipped": r.get("status") == "skipped"}
        rows.append({"line": k["line"], "id": k["id"], "lang": k["lang"], "expected": k["expected_verdict"], "defect": k["defect"],
                     "prompt": chat_text(src["query"]), "reference": src.get("ground_truth"), "response": src["response"],
                     "context": src.get("context"), "expected_actions": src.get("expected_actions"), "scores": scores})
    judge = next(u["model_name"] for u in run["per_model_usage"] if u["model_name"] != "azure_ai_evaluation")
    return {"ds": ds, "metrics": list(thresholds), "thresholds": thresholds, "rows": rows, "run": run, "judge": judge,
            "seconds": seconds(run["duration"]), "sample_sent": by_id[key[0]["id"]]["datasource_item"], "sample_result": slim(by_id[key[0]["id"]])}


def main():
    payload = {"metric_defs": METRIC_DEFS, "datasets": []}
    for d in sorted(p for p in DATA.iterdir() if p.is_dir()):
        spec = (d / "taskspec.yaml").read_text(encoding="utf-8")
        payload["datasets"].append({**load_dataset(d.name), "notes": NOTES[d.name],
                                    "title": re.search(r'^title:\s*"?(.*?)"?\s*$', spec, re.M).group(1),
                                    "task": re.search(r"^task:\s*(\S+)", spec, re.M).group(1)})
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
<title>Microsoft Foundry evaluation · csp-baseline</title>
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
const pct = v => v == null ? "–" : (Math.round(v * 1000) / 10) + "%";
const f2 = v => v == null ? "–" : (Math.round(v * 100) / 100).toFixed(2);
const sum = a => a.reduce((x, y) => x + y, 0);

/*__HELPERS__*/

function addSlide(title, build) {
  const el = h("section", {class: "slide", "aria-label": title});
  slides.push({title, el, build, built: false});
  deck.append(el);
}
function tile(v, l, d) { return h("div", {class: "tile"}, h("div", {class: "v", style: v.length > 14 ? "font-size:17px;word-break:break-all" : ""}, v), h("div", {class: "l"}, l), d ? h("div", {class: "d"}, d) : null); }
const inLang = (r, lang) => lang === "all" || r.lang === lang;
const scale = m => D.metric_defs[m][1];
const norm = (m, v) => v == null ? null : scale(m) === "1–5" ? (v - 1) / 4 : v;

// confusion counts of one evaluator against the answer key; th overrides the default threshold
function ak(ds, metric, lang = "all", th = ds.thresholds[metric]) {
  const c = {tp: 0, fn: 0, tn: 0, fp: 0, err: 0};
  ds.rows.filter(r => inLang(r, lang)).forEach(r => {
    const s = r.scores[metric];
    if (!s || s.value == null) { c.err++; return; }
    const judged = s.value >= th ? "pass" : "fail";
    if (r.expected === "fail") c[judged === "fail" ? "tp" : "fn"]++; else c[judged === "pass" ? "tn" : "fp"]++;
  });
  c.n = c.tp + c.fn + c.tn + c.fp;
  c.agreement = c.n ? (c.tp + c.tn) / c.n : null;
  return c;
}
function meanOf(ds, metric, lang, which) {
  const v = ds.rows.filter(r => inLang(r, lang) && (which === "good") === (r.expected === "pass")).map(r => r.scores[metric]?.value).filter(x => x != null);
  return v.length ? norm(metric, sum(v) / v.length) : null;
}
function best(ds) {
  return [...ds.metrics].sort((a, b) => { const x = ak(ds, a), y = ak(ds, b); return (y.agreement ?? -1) - (x.agreement ?? -1) || x.fp - y.fp; })[0];
}
const runErrors = ds => sum(ds.run.per_testing_criteria_results.map(c => c.errored));

// ======================= Slide: title =======================
addSlide("Title", el => {
  el.append(
    h("div", {class: "kicker"}, "Microsoft Foundry evaluations · bring your own inference"),
    h("h1", {}, "csp-baseline: ten use cases evaluated on Azure"),
    h("p", {class: "sub"}, "Ten datasets of 30 cases each (lines 1–20 Traditional Chinese, 21–30 English), scored with Foundry dataset evaluation. Each use case gets three slides: results, the evaluators and what the judge said, and the request/response with a case explorer. Same layout as the Amazon Bedrock and Google Cloud decks."),
    h("div", {class: "tiles"},
      tile("controlled-responses-v1", "Responses scored", "hand-written, about a third with one planted defect; no model generated them"),
      tile(D.datasets[0].judge, "Judge model", "deployment gpt-5.5"),
      tile(String(sum(D.datasets.map(d => d.rows.length))), "Cases scored", `${D.datasets.length} datasets, ${sum(D.datasets.map(d => d.metrics.length))} evaluator runs`),
      tile("2026-12-26", "Run date", "dataset rows sent inline, not uploaded")),
    h("h3", {}, "What was evaluated"),
    h("table", {}, h("tr", {}, h("th", {}, "Run"), h("th", {}, "Input file"), h("th", {}, "What it tells you")),
      h("tr", {}, h("td", {}, "Controlled responses"), h("td", {}, "datasets/*/azure/byoi.jsonl (query, response, ground_truth; context for translation, summarization and RAG; tool calls and actions for the agent)"),
        h("td", {}, "Whether each Foundry evaluator fails the planted defects and passes the good responses. The answer key gives the right verdict."))),
    h("p", {class: "muted small", style: "margin-top:14px"}, "Source: benchmarks/csp-baseline/results/azure/ (PR #17). This deck re-reads those files; nothing was re-run. No model generated answers in this run, so there is no model-quality figure."));
});

// ======================= Slide: method =======================
addSlide("Method and evaluator definitions", el => {
  const t = h("table", {}, h("tr", {}, h("th", {}, "Evaluator"), h("th", {}, "Kind"), h("th", {}, "Scale"), h("th", {}, "Pass"), h("th", {}, "What it checks"), h("th", {}, "Used in")));
  for (const [k, [kind, sc, def]] of Object.entries(D.metric_defs)) {
    const used = D.datasets.filter(d => d.metrics.includes(k));
    if (used.length) t.append(h("tr", {}, h("td", {}, h("b", {}, k)), h("td", {class: "muted small"}, kind), h("td", {class: "small"}, sc), h("td", {class: "small"}, "≥ " + used[0].thresholds[k]),
      h("td", {class: "small"}, def), h("td", {class: "small muted"}, used.map(d => d.ds.slice(0, 2)).join(", "))));
  }
  const t2 = h("table", {}, h("tr", {}, h("th", {}, "Report figure"), h("th", {}, "How it is computed")),
    [["Pass", "Foundry's own verdict: score ≥ the evaluator's default threshold (3 on the 1–5 scale)."],
     ["Agreement with answer key", "(defects failed + good responses passed) ÷ scored cases, per evaluator."],
     ["Defects caught", "responses with a planted defect that the evaluator failed ÷ all scored planted defects."],
     ["Good rejected", "responses without a defect that the evaluator failed ÷ all scored good responses."],
     ["No score", "cases an evaluator skipped as not applicable; left out of the figures above."]].map(([a, b]) => h("tr", {}, h("td", {}, h("b", {}, a)), h("td", {}, b))));
  el.append(h("div", {class: "kicker"}, "How to read this report"), h("h2", {}, "Method and evaluator definitions"),
    h("p", {class: "sub"}, "Definitions are summaries, not the evaluators' prompts."),
    collapsible("Evaluators used (Foundry built-in, plus a string check)", t, true), collapsible("Figures derived for this report", t2, false));
});

// ======================= Slide: summary =======================
addSlide("Summary across use cases", el => {
  const t = h("table", {}, h("tr", {}, h("th", {}, "Use case"), h("th", {}, "Evaluator"), h("th", {class: "num"}, "Agreement with key"),
    h("th", {class: "num"}, "Defects caught"), h("th", {class: "num"}, "Good rejected"), h("th", {class: "num"}, "No score")));
  D.datasets.forEach(ds => {
    const b = best(ds);
    ds.metrics.forEach((m, i) => {
      const c = ak(ds, m);
      t.append(h("tr", {class: "click", onclick: () => go(ds._first), title: "Open this use case"},
        i === 0 ? h("td", {rowspan: ds.metrics.length}, h("b", {}, ds.ds), h("div", {class: "muted small"}, ds.title)) : null,
        h("td", {}, m, m === b ? h("span", {class: "muted small"}, "  ★ best") : null),
        h("td", {class: "num"}, h("span", {class: "inline-bar", style: `width:${Math.round(c.agreement * 70)}px;background:var(--series-1)`}), pct(c.agreement)),
        h("td", {class: "num"}, `${c.tp} / ${c.tp + c.fn}`), h("td", {class: "num"}, `${c.fp} / ${c.fp + c.tn}`), h("td", {class: "num"}, String(c.err))));
    });
  });
  const defects = D.datasets.flatMap(ds => ds.rows.filter(r => r.expected === "fail").map(r => ds.metrics.some(m => r.scores[m]?.value != null && r.scores[m].value < ds.thresholds[m])));
  el.append(h("div", {class: "kicker"}, "Overview"), h("h2", {}, "Summary: few good answers rejected, many defects missed"),
    h("ul", {class: "small", style: "padding-left:18px"},
      h("li", {}, `At default thresholds, at least one evaluator caught ${defects.filter(Boolean).length} of the ${defects.length} planted defects.`),
      h("li", {}, "Classification, extraction, closed QA and open generation each have a perfect evaluator. Translation is the weakest: 3 of 9 defects caught."),
      h("li", {}, "Many misses come from the pass threshold: the judge describes the defect, then scores it 3 or 4 out of 5. See the next slide.")),
    h("p", {class: "small muted"}, "★ = agrees best with the key, ties broken by fewer good responses rejected. Click a row to open that use case. With 30 cases per dataset, a difference of one or two cases is within noise."), t);
});

// ======================= Slide: threshold =======================
addSlide("Pass threshold", el => {
  let th = 4;
  const box = h("div", {});
  el.append(h("div", {class: "kicker"}, "What if the pass mark were higher?"), h("h2", {}, "The default pass mark of 3 out of 5 lets visible defects through"),
    h("p", {class: "sub"}, "The saved 1–5 scores, re-judged with a stricter pass mark. Nothing was re-run. Evaluators scored 0/1 are not affected and are left out."),
    h("div", {class: "toolbar"}, h("span", {class: "muted small"}, "Compare the default (≥ 3) with"), segButtons("Pass mark", [[4, "pass ≥ 4"], [5, "pass = 5"]], th, k => { th = k; draw(); })), box);
  function draw() {
    const names = [...new Set(D.datasets.flatMap(d => d.metrics))].filter(m => scale(m) === "1–5");
    const t = h("table", {}, h("tr", {}, h("th", {}, "Evaluator"), h("th", {}, "Used in"), h("th", {class: "num"}, "Caught at ≥ 3"), h("th", {class: "num"}, `Caught at ${th === 5 ? "5" : "≥ 4"}`), h("th", {class: "num"}, "Good rejected at ≥ 3"), h("th", {class: "num"}, `Good rejected at ${th === 5 ? "5" : "≥ 4"}`)));
    names.forEach(m => {
      const used = D.datasets.filter(d => d.metrics.includes(m));
      const tot = x => { const cs = used.map(d => ak(d, m, "all", x)); return {tp: sum(cs.map(c => c.tp)), d: sum(cs.map(c => c.tp + c.fn)), fp: sum(cs.map(c => c.fp)), g: sum(cs.map(c => c.fp + c.tn))}; };
      const a = tot(3), b = tot(th);
      t.append(h("tr", {}, h("td", {}, h("b", {}, m)), h("td", {class: "small muted"}, used.map(d => d.ds.slice(0, 2)).join(", ")), h("td", {class: "num"}, `${a.tp} / ${a.d}`), h("td", {class: "num"}, h("b", {}, `${b.tp} / ${b.d}`)),
        h("td", {class: "num"}, `${a.fp} / ${a.g}`), h("td", {class: "num"}, h("span", {class: b.fp > a.fp ? "pill-bad" : ""}, `${b.fp} / ${b.g}`))));
    });
    const sim = D.datasets.filter(d => d.metrics.includes("similarity"));
    const t2 = h("table", {}, h("tr", {}, h("th", {}, "similarity, by use case"), h("th", {class: "num"}, "≥ 3"), h("th", {class: "num"}, th === 5 ? "5" : "≥ 4"), h("th", {class: "num"}, "Good rejected")),
      sim.map(d => { const a = ak(d, "similarity"), b = ak(d, "similarity", "all", th); return h("tr", {}, h("td", {}, d.ds), h("td", {class: "num"}, `${a.tp} / ${a.tp + a.fn}`), h("td", {class: "num"}, h("b", {}, `${b.tp} / ${b.tp + b.fn}`)), h("td", {class: "num"}, String(b.fp))); }));
    box.replaceChildren(h("div", {class: "row"}, h("div", {class: "col"}, t), h("div", {class: "col", style: "max-width:460px"}, t2)));
  }
  draw();
  el.append(h("p", {class: "small muted"}, "The stricter mark is tried on the same 300 cases it is judged on, so treat it as a lead: confirm it on new cases before adopting it."));
});

// ======================= Slide: data quality =======================
addSlide("Data quality: scores filled in after errors", el => {
  const t = h("table", {}, h("tr", {}, h("th", {}, "Use case"), h("th", {}, "Evaluator"), h("th", {class: "num"}, "Errors in run file"), h("th", {class: "num"}, "Errors in saved scores"), h("th", {}, "")));
  let total = 0, cases = 0;
  D.datasets.forEach(ds => {
    cases += ds.run.result_counts.errored; total += runErrors(ds);
    ds.run.per_testing_criteria_results.filter(c => c.errored).forEach(c => {
      const now = ds.rows.filter(r => r.scores[c.testing_criteria].value == null && !r.scores[c.testing_criteria].skipped).length;
      t.append(h("tr", {}, h("td", {}, ds.ds), h("td", {}, c.testing_criteria), h("td", {class: "num"}, String(c.errored)), h("td", {class: "num"}, String(now)), h("td", {class: "small muted"}, c.testing_criteria === best(ds) ? "★ best evaluator here" : "")));
    });
  });
  el.append(h("div", {class: "kicker"}, "Read before quoting the numbers"), h("h2", {}, `${total} scores errored in the original runs and were filled in later`),
    h("div", {class: "tiles"}, tile(String(total), "Evaluator scores that errored", "of 1,110"), tile(String(cases), "Cases affected", "of 300"), tile(String(D.datasets.find(d => d.ds === "10-agent").run.result_counts.errored), "of them in 10-agent", "of 30 cases")),
    h("p", {class: "sub"}, "The run files record these errors, but the saved scores contain a valid result for every one of them, under the same run id. The saved scores also use more tokens than the run files report. That suggests the failed calls were retried. The results folder does not say how, and does not mark which scores were filled in."),
    h("p", {class: "small"}, "Every figure in this deck uses the saved scores. They match results/azure/report.md."), t);
});

// ======================= Per use case =======================
D.datasets.forEach(ds => {
  ds._first = slides.length;
  addSlide(`${ds.ds} · results`, el => buildResults(el, ds));
  addSlide(`${ds.ds} · evaluators & judge reasons`, el => buildJudge(el, ds));
  addSlide(`${ds.ds} · request/response & cases`, el => buildTrace(el, ds));
});
function header(el, ds, part) { el.append(h("div", {class: "kicker"}, `${ds.ds} · ${ds.task} · ${part} · Microsoft Foundry`), h("h2", {}, ds.title)); }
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
  el.append(h("div", {class: "toolbar", style: "flex-wrap:wrap"},
    h("span", {class: "muted small"}, "Language"), segButtons("Language", [["all", "All 30"], ["zh-TW", "zh-TW (20)"], ["en", "English (10)"]], lang, k => { lang = k; render(); }),
    h("label", {class: "muted small", style: "margin-left:12px"}, "Evaluator for tiles ", select("Evaluator", ds.metrics.map(m => [m, m]), metric, k => { metric = k; render(); }))), body);
  function render() {
    const c = ak(ds, metric, lang);
    const tiles = h("div", {class: "tiles"},
      tile(pct(c.agreement), `Agreement with answer key · ${metric}`, `${c.tp + c.tn} of ${c.n} scored cases`),
      tile(`${c.tp} / ${c.tp + c.fn}`, "Planted defects caught", c.tp + c.fn ? pct(c.tp / (c.tp + c.fn)) + " recall" : ""),
      tile(`${c.fp} / ${c.fp + c.tn}`, "Good responses rejected", c.fp + c.tn ? pct(c.fp / (c.fp + c.tn)) + " false-reject rate" : ""),
      tile(String(c.err), "No score", c.err ? "skipped as not applicable" : "every case scored"));
    const left = h("div", {class: "col"}, h("h3", {}, "Mean score per evaluator, good vs defective responses"), barChart(ds.metrics.map(m => ({label: m, values: {good: meanOf(ds, m, lang, "good"), defect: meanOf(ds, m, lang, "defect")}})), ["good", "defect"]),
      h("p", {class: "small muted"}, "1–5 scores are rescaled to 0–1 here, so the default pass mark of 3 sits at 0.50. A small gap means the evaluator barely separates good from defective."));
    const tbl = h("table", {}, h("tr", {}, h("th", {}, "Evaluator"), h("th", {class: "num"}, "Agreement"), h("th", {class: "num"}, "Defects caught"), h("th", {class: "num"}, "Good rejected"), h("th", {class: "num"}, "No score")));
    ds.metrics.forEach(m => { const x = ak(ds, m, lang); tbl.append(h("tr", {}, h("td", {}, m), h("td", {class: "num"}, pct(x.agreement)), h("td", {class: "num"}, `${x.tp} / ${x.tp + x.fn}`), h("td", {class: "num"}, `${x.fp} / ${x.fp + x.tn}`), h("td", {class: "num"}, String(x.err)))); });
    left.append(collapsible("Table view: every evaluator against the answer key", tbl, false));
    const types = [...new Set(ds.rows.filter(r => r.expected === "fail" && inLang(r, lang)).map(r => r.defect))];
    // evaluators as rows: the agent dataset has nine of them
    const dt = h("table", {}, h("tr", {}, h("th", {}, "Evaluator"), types.map(t => h("th", {class: "num small"}, t.replaceAll("_", " ")))));
    ds.metrics.forEach(m => dt.append(h("tr", {}, h("td", {class: "small"}, m), types.map(t => {
      const rs = ds.rows.filter(r => r.defect === t && inLang(r, lang)), scored = rs.filter(r => r.scores[m]?.value != null);
      const caught = scored.filter(r => r.scores[m].value < ds.thresholds[m]).length;
      return h("td", {class: "num"}, scored.length ? h("span", {class: caught === rs.length ? "pill-ok" : "pill-bad"}, `${caught}/${rs.length}`) : h("span", {class: "muted small"}, "skip"));
    }))));
    const right = h("div", {class: "col", style: "max-width:600px"}, h("h3", {}, "Defects caught by type"), h("div", {style: "overflow-x:auto"}, dt));
    body.replaceChildren(tiles, collapsible("Findings", h("ul", {class: "small", style: "margin:0;padding-left:18px"}, ds.notes.map(n => h("li", {style: "margin:3px 0"}, n))), true), h("div", {class: "row"}, left, right));
  }
  render();
}
function select(label, opts, cur, onPick) {
  const e = h("select", {"aria-label": label, style: "font:inherit;font-size:13px;padding:3px 6px;border-radius:6px;border:1px solid var(--line);background:var(--surface-1);color:var(--text-primary)"},
    opts.map(([k, l]) => h("option", {value: k, selected: k === cur}, l)));
  e.onchange = () => onPick(e.value);
  return e;
}
const scoreText = s => s?.skipped ? "skipped" : f2(s?.value);
function reasons(ds, r) {
  const t = h("table", {}, h("tr", {}, h("th", {}, "Evaluator"), h("th", {class: "num"}, "Score"), h("th", {}, "Verdict"), h("th", {}, "Judge's reason")));
  ds.metrics.forEach(m => { const s = r.scores[m]; t.append(h("tr", {}, h("td", {}, m), h("td", {class: "num"}, scoreText(s)), h("td", {style: "white-space:nowrap"}, badge(s?.value, ds.thresholds[m])), h("td", {class: "small"}, s?.explanation || h("span", {class: "muted"}, "none: computed, no judge")))); });
  return t;
}

function buildJudge(el, ds) {
  header(el, ds, "2 / 3 evaluators & judge reasons");
  const box = h("div", {});
  const draw = i => { const r = ds.rows[i]; box.replaceChildren(h("p", {class: "small"}, "Answer key: ", verdictBadge(r.expected), r.defect ? ` defect: ${r.defect}` : ""), reasons(ds, r)); };
  // start on a planted defect the best evaluator missed, if there is one
  const b = best(ds), missed = ds.rows.findIndex(r => r.expected === "fail" && r.scores[b].value >= ds.thresholds[b]);
  const start = missed >= 0 ? missed : ds.rows.findIndex(r => r.expected === "fail");
  draw(start);
  const mt = h("table", {}, h("tr", {}, h("th", {}, "Evaluator"), h("th", {}, "What it checks"), h("th", {}, "Pass rule"), h("th", {}, "Scores seen")));
  ds.metrics.forEach(m => mt.append(h("tr", {}, h("td", {}, h("b", {}, m), h("div", {class: "muted small"}, D.metric_defs[m][0])), h("td", {class: "small"}, D.metric_defs[m][2]), h("td", {class: "small muted"}, `≥ ${ds.thresholds[m]} (${scale(m)})`),
    h("td", {class: "small"}, [...new Set(ds.rows.map(r => r.scores[m]?.value).filter(v => v != null))].sort((x, y) => x - y).join(" · ")))));
  const first = ds.rows[0];
  el.append(tabs([
    {label: "Judge reasons", body: h("div", {}, h("div", {class: "toolbar"}, select("Case", ds.rows.map((r, i) => [String(i), `${r.line}. ${r.id}${r.defect ? " · defect: " + r.defect : ""}`]), String(start), i => draw(+i))), box)},
    {label: "Evaluators", body: mt},
    {label: "Task prompt (model input)", body: h("div", {}, h("p", {class: "small muted"}, `Line 1 (${first.id}): the prompt the response was written for, and the reference answer.`),
      h("h3", {}, "Prompt (query)"), code(first.prompt), h("h3", {}, "Reference (ground_truth)"), code(first.reference ?? "–"), first.context ? collapsible("context", code(first.context), false) : null)},
  ]));
}

function buildTrace(el, ds) {
  header(el, ds, "3 / 3 request/response & cases");
  el.append(
    h("p", {class: "small muted"}, "The evaluation request itself was not saved, so ① shows the row that was sent. ② is Foundry's result for that row and ③ is the run record, both as saved in results/azure/raw."),
    collapsible(`① One dataset row sent (line 1, ${ds.rows[0].id})`, code(ds.sample_sent), false),
    collapsible("② Response for that case: scores, reasons, judge input and output", code(ds.sample_result), false),
    collapsible(`③ Run record (${ds.seconds} s)${runErrors(ds) ? ", with the original error counts" : ""}`, code(ds.run), false),
    caseExplorer(ds));
}

function caseExplorer(ds) {
  let filter = "all";
  const table = h("table", {}), fails = (r, m) => r.scores[m]?.value != null && r.scores[m].value < ds.thresholds[m];
  const wrong = r => ds.metrics.some(m => r.scores[m]?.value != null && fails(r, m) !== (r.expected === "fail"));
  const seg = segButtons("Filter cases", [["all", "All"], ["disagree", "Any evaluator ≠ key"], ["defect", "Planted defects"], ["missed", "Missed by every evaluator"]], filter, k => { filter = k; draw(); });
  function draw() {
    table.replaceChildren(h("tr", {}, h("th", {}, "#"), h("th", {}, "Lang"), h("th", {}, "Prompt"), h("th", {}, "Key"), h("th", {}, "Defect"), ds.metrics.map(m => h("th", {class: "num small"}, m.replaceAll("_", " ")))));
    const rows = ds.rows.filter(r => filter === "all" || (filter === "disagree" && wrong(r)) || (filter === "defect" && r.expected === "fail") || (filter === "missed" && r.expected === "fail" && !ds.metrics.some(m => fails(r, m))));
    if (!rows.length) table.append(h("tr", {}, h("td", {colspan: 5 + ds.metrics.length, class: "muted"}, "No cases.")));
    rows.forEach(x => {
      const tr = h("tr", {class: "click", tabindex: 0, "aria-expanded": "false"},
        h("td", {class: "num"}, x.line), h("td", {}, x.lang), h("td", {class: "small"}, ((x.prompt || "").split("\n").filter(Boolean).pop() || "").slice(0, 60)),
        h("td", {}, verdictBadge(x.expected)), h("td", {class: "small muted"}, x.defect || ""),
        ds.metrics.map(m => h("td", {class: "num"}, x.scores[m]?.skipped ? h("span", {class: "badge na"}, "skipped") : h("span", {}, x.scores[m]?.value ?? "–", " ", badge(x.scores[m]?.value, ds.thresholds[m])))));
      let detail = null;
      const toggle = () => {
        if (detail) { detail.remove(); detail = null; tr.setAttribute("aria-expanded", "false"); return; }
        detail = h("tr", {class: "detail"}, h("td", {colspan: 5 + ds.metrics.length}, h("div", {class: "row"},
          h("div", {class: "col"}, h("h3", {}, "Prompt"), code(x.prompt), h("h3", {}, "Reference"), code(x.reference ?? "–"),
            x.context ? collapsible("context", code(x.context), false) : null, x.expected_actions ? collapsible("expected_actions", code(x.expected_actions), false) : null,
            h("h3", {}, "Controlled response"), code(x.response)),
          h("div", {class: "col"}, h("h3", {}, "Scores and reasons"), reasons(ds, x)))));
        tr.after(detail); tr.setAttribute("aria-expanded", "true");
      };
      tr.addEventListener("click", toggle);
      tr.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); toggle(); } });
      table.append(tr);
    });
  }
  draw();
  return collapsible(`Case explorer: all ${ds.rows.length} cases (click a row for prompt, response, scores and reasons)`, h("div", {}, h("div", {class: "toolbar"}, seg), h("div", {style: "overflow-x:auto"}, table)), true);
}

/*__NAV__*/
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
