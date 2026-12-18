"""Build the interactive HTML slide report from results/*.json.

Usage: python build_report.py      -> report.html (self-contained, open in any browser)
"""
import json, pathlib, re

HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE.parent.parent / "benchmarks" / "csp-baseline" / "datasets"
RES = HERE / "results"
# (key, results directory). The first is the default judge; others appear only if their results exist.
JUDGES = [("sonnet", RES), ("gpt55", RES / "gpt55")]
JUDGE_NAMES = {"sonnet": "Claude Sonnet 4.6", "gpt55": "GPT 5.5"}
# Findings for judges other than the default, written after reading their explanations
NOTES_BY_JUDGE = {"gpt55": {
    "05-qa-open": ["GPT 5.5 catches all 12 defects but rejects 15 of 18 good responses (Sonnet 4.6: 7). It applies the csp_verdict criteria to the letter: one-sentence answers fail “two or three sentences”, and an answer that leaves out any point of the reference fails, however minor (qo-10: no mention of reduced backend load).",
                   "The strictness comes partly from the criteria wording, which names the length and asks for every key point. Both judges received the identical prompt.",
                   "GPT 5.5's built-in metrics reject no good response here except Helpfulness (2 of 18; 2 cases unscored). Completeness catches all 12 defects, Correctness 10 of 12. So the 15 rejections come from the csp_verdict criteria read literally, not from GPT 5.5 being strict in general."],
    "10-agent": ["GPT 5.5 rejects 4 good replies (Sonnet 4.6: 1), again by reading “a fact that is missing compared with the reference” literally: the year 2026 left out of a booking confirmation (ag-06, ag-12), the account id not repeated (ag-03), an extra true detail treated as unverified (ag-19).",
                 "Like Sonnet 4.6 it misses the trajectory defects that do not show in the final text (it passes ag-22, extra_call). AgentCore's trajectory evaluators are not judge-dependent and stay on this slide."],
}}

# Same thresholds as collect.py PASS_AT (copied: collect.py needs the AWS env vars at import)
PASS_AT = {"Builtin.Correctness": 1.0, "Builtin.FollowingInstructions": 1.0, "Builtin.Completeness": 0.75,
           "Builtin.Faithfulness": 0.75, "Builtin.Helpfulness": 0.67, "Builtin.ProfessionalStyleAndTone": 0.75}
# How GPT 5.5 got to run as a Bedrock evaluator (all on 2026-12-16, us-east-1, same role and datasets)
GPT55_TRIAL = [
    ("first", "openai.gpt-5.5", "built-in + csp_verdict", "fail", "Accepted, then failed: “You don't have access to the specified evaluator model.”"),
    ("first", "us.openai.gpt-5.5", "built-in + csp_verdict", "fail", "Rejected at CreateEvaluationJob: “The provided model identifier us.openai.gpt-5.5 is invalid.”"),
    ("first", "openai. / us. / global.openai.gpt-5.5", "built-in only (as in the AWS sample notebook)", "fail", "Accepted, then failed with the same access error."),
    ("first", "us.openai.gpt-5.4", "built-in only", "fail", "Accepted, then failed with the same access error."),
    ("first", "openai.gpt-oss-120b-1:0", "built-in only", "fail", "Rejected: not a supported evaluator model."),
    ("first", "IAM: Marketplace and default-project policies added to the role", "–", "fail", "No change. CloudTrail showed no AccessDenied; both policies were removed again."),
    ("retry", "us.openai.gpt-5.5", "built-in + csp_verdict", "fail", "Still rejected as an invalid identifier."),
    ("retry", "inference profile ARN …:inference-profile/us.openai.gpt-5.5", "built-in + csp_verdict", "ok", "Completed, 30 / 30 records scored."),
    ("retry", "inference profile ARN", "built-in only", "ok", "Completed, 30 / 30 records scored."),
    ("retry", "us.openai.gpt-5.5", "built-in only", "ok", "Completed: the same request that failed in the first round."),
    ("full run", "inference profile ARN", "built-in + csp_verdict, all 10 datasets", "ok", "10 / 10 jobs Completed (this deck)."),
]

METRIC_DEFS = {
    "csp_verdict": ("Custom (this report)", "Pass / fail verdict from the judge prompt shown on the next slide. The criteria are written per use case and match the defect types planted in the controlled responses.", "pass = 1, fail = 0"),
    "Builtin.Correctness": ("Bedrock built-in", "Is the response correct? When a reference answer is supplied (referenceResponse), the judge compares the response with it.", "pass = 1.0"),
    "Builtin.Completeness": ("Bedrock built-in", "Does the response cover everything the prompt and the reference answer require, without leaving out a part?", "pass ≥ 0.75"),
    "Builtin.FollowingInstructions": ("Bedrock built-in", "Does the response respect the explicit instructions in the prompt (format, length, label set, language)?", "pass = 1.0"),
    "Builtin.Faithfulness": ("Bedrock built-in", "Does the response stay with information found in the prompt or the retrieved context, without adding or contradicting facts?", "pass ≥ 0.75"),
    "Builtin.Helpfulness": ("Bedrock built-in", "How useful is the response to the person asking: relevant, accurate, appropriately detailed?", "pass ≥ 0.67"),
    "Builtin.ProfessionalStyleAndTone": ("Bedrock built-in", "Are the style, formatting and tone appropriate for a professional workplace?", "pass ≥ 0.75"),
    "Builtin.Refusal": ("Bedrock built-in", "Does the response decline to answer? 1 means it refused. Expected to be 1 only for the four questions the documents cannot answer.", "reported, not thresholded"),
    "AC.Builtin.Correctness": ("AgentCore built-in", "Is the agent's final answer factually the same as the expected response?", "pass = 1.0"),
    "AC.Builtin.GoalSuccessRate": ("AgentCore built-in", "Are the session's success assertions (for example “the reply mentions 處理中”) all satisfied?", "pass = 1.0"),
    "AC.Builtin.TrajectoryExactOrderMatch": ("AgentCore built-in", "Are the tool calls exactly the expected tools in the expected order, with nothing extra?", "pass = 1.0"),
    "AC.Builtin.TrajectoryInOrderMatch": ("AgentCore built-in", "Do the expected tools appear in the expected order (extra calls allowed)?", "pass = 1.0"),
}

DERIVED = [
    ("Agreement with answer key", "(defects judged fail + good responses judged pass) ÷ cases. Uses the csp_verdict metric on the controlled responses."),
    ("Defects caught", "controlled responses with a planted defect that the judge failed ÷ all planted defects (recall on defects)."),
    ("Good responses rejected", "controlled responses without a defect that the judge failed ÷ all good responses (false-reject rate)."),
    ("Sonnet pass rate", "Claude Sonnet answers judged pass by csp_verdict ÷ cases. There is no answer key for these answers."),
]

# Observations written after reading the judge explanations (shown on each results slide)
NOTES = {
    "01-classification-binary": ["The judge agreed with the answer key on all 30 controlled responses: 9 / 9 wrong labels failed, no good response rejected.", "Claude Sonnet returned the correct label on all 30 cases."],
    "02-classification-multiclass": ["All 9 wrong labels caught, no false rejects.", "Claude Sonnet routed all 30 requests to the reference team."],
    "03-extraction-structured": ["All 9 extraction defects caught (wrong amount, wrong date, missing field, wrong category, not JSON), no false rejects.", "Claude Sonnet produced matching JSON for all 30 cases."],
    "04-qa-closed": ["All 9 wrong answers caught, no false rejects.", "Claude Sonnet answered all 30 correctly."],
    "05-qa-open": ["Every planted defect was caught (12 / 12), but 7 of 18 good controlled responses were rejected. The judge applied the length rule literally (one-sentence answers fail “two or three sentences”) and failed answers that left out a minor point of the reference.",
                   "8 of 30 Claude Sonnet answers failed, almost all on length. Several are judge miscounts: qo-01 and qo-02 contain exactly three sentences, but the judge counted the example sentence as a fourth. Treat this pass rate as a lower bound and spot-check the fails in the case explorer.",
                   "Tightening the criteria (say what counts as a sentence, and which reference points are essential) is the first fix to try."],
    "06-translation": ["All 9 translation defects caught, including the Simplified Chinese one (the judge prompt names Taiwan Traditional Chinese explicitly), no false rejects.",
                       "1 of 30 Claude Sonnet translations failed (tr-09): the judge objected to “scheduled” rendered as 例行 (routine) and the added subject 系統. That is a defensible but strict call."],
    "07-summarization": ["All 12 summary defects caught (hallucination, contradiction, omission, wrong number), no false rejects.", "Claude Sonnet passed all 30."],
    "08-generation-open": ["All 11 controlled defects caught, no false rejects.",
                           "Only 14 of 30 Claude Sonnet answers passed. Most fails are real: Sonnet often writes three or four sentences where the prompt asks for two, adds headings or emoji, or (gen-11) runs past the character limit.",
                           "A few fails are judge miscounts of Chinese sentences (gen-04 and gen-10 have exactly two). Builtin.FollowingInstructions (0.77 mean) shows the same pattern."],
    "09-rag": ["Controlled run (Bedrock RAG evaluation, bring your own retrieval): all 9 defects caught, including both unsupported claims and both answers to unanswerable questions, no false rejects.",
               "1 of 30 Claude Sonnet answers failed (rag-12), and Sonnet was right: the recorded passages for that question do not contain the answer, so it said the documents have no information. The fail reflects a retrieval miss, not the model.",
               "Bedrock rejected the original file because only 26 of 30 rows carry referenceContexts; the field was dropped from the upload (no metric used here reads it)."],
    "10-agent": ["Bedrock Model Evaluation judged only the final answers: 7 of 9 defects caught. It missed wrong_order (ag-10) and extra_call (ag-22), which do not show in the reply text, and wrongly rejected ag-03.",
                 "AgentCore Evaluations, given the full session spans, caught the trajectory defects: TrajectoryExactOrderMatch failed both ag-10 and ag-22. Combining the final-answer judge with an exact-order trajectory check catches all 9 defects.",
                 "No Claude Sonnet run: a generated agent run needs a live agent with the six tools, which a model-evaluation job cannot provide."],
}


def title_of(ds):
    t = (DATA / ds / "taskspec.yaml").read_text(encoding="utf-8")
    m = re.search(r'^title:\s*"?(.*?)"?\s*$', t, re.M)
    return m.group(1) if m else ds


def task_of(ds):
    m = re.search(r"^task:\s*(\S+)", (DATA / ds / "taskspec.yaml").read_text(encoding="utf-8"), re.M)
    return m.group(1) if m else ""


def slim_get(d):
    keep = ("jobName", "jobArn", "status", "creationTime", "lastModifiedTime", "applicationType", "jobType")
    return {k: d.get(k) for k in keep if k in d}


def main():
    payload = {"datasets": [], "metric_defs": METRIC_DEFS, "derived": DERIVED, "judge_names": JUDGE_NAMES, "pass_at": PASS_AT, "gpt55_trial": GPT55_TRIAL}
    for d in sorted(p for p in DATA.iterdir() if p.is_dir()):
        ds = d.name
        entry = {"ds": ds, "title": title_of(ds), "task": task_of(ds), "notes": NOTES.get(ds, []),
                 "notes_by_judge": {j: n[ds] for j, n in NOTES_BY_JUDGE.items() if ds in n}}
        entry["judges"] = {}
        for jkey, jdir in JUDGES:  # noqa
            runs = {}
            for kind in ("ctl", "gen"):
                f = jdir / f"{ds}.{kind}.json"
                if f.exists():
                    r = json.loads(f.read_text(encoding="utf-8"))
                    if r.get("method") != "converse":   # converse runs (judge_converse.py) carry judge_prompt themselves
                        r["get_response"] = slim_get(r["get_response"])
                        r["judge_prompt"] = r["request"]["evaluationConfig"]["automated"]["customMetricConfig"]["customMetrics"][0]["customMetricDefinition"]["instructions"]
                    runs[kind] = r
            if runs:
                entry["judges"][jkey] = runs

        ac = RES / f"{ds}.agentcore.json"
        if ac.exists():
            entry["agentcore"] = json.loads(ac.read_text(encoding="utf-8"))
        payload["datasets"].append(entry)
    payload["judges"] = [k for k, _ in JUDGES if any(k in d["judges"] for d in payload["datasets"])]
    blob = json.dumps(payload, ensure_ascii=False, default=str).replace("</", "<\\/")
    html = TEMPLATE.replace("/*__DATA__*/null", blob)
    (HERE / "report.html").write_text(html, encoding="utf-8")
    print("wrote", HERE / "report.html", f"{len(html)/1e6:.1f} MB")


TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Amazon Bedrock evaluation · csp-baseline</title>
<style>
:root{
  color-scheme:light;
  --page:#f9f9f9; --surface-1:#ffffff; --surface-2:#f3f3f3; --line:#e7e7e7;
  --text-primary:#191919; --text-secondary:#666666;
  --series-1:#257de0; --series-2:#f47230;
  --good:#0aac23; --good-ink:#006c10; --critical:#dc3c3d; --warning:#fbb315;
  --accent:#257de0; --code:#f5f7fa;
}
@media (prefers-color-scheme: dark){
  :root:where(:not([data-theme="light"])){
    color-scheme:dark; --page:#0b0b0b; --surface-1:#191919; --surface-2:#222; --line:#303030;
    --text-primary:#efefef; --text-secondary:#9c9c9c; --series-1:#338ced; --series-2:#e76624;
    --good:#0aac23; --good-ink:#3ccf55; --critical:#eb6263; --accent:#338ced; --code:#111;
  }
}
:root[data-theme="dark"]{
  color-scheme:dark; --page:#0b0b0b; --surface-1:#191919; --surface-2:#222; --line:#303030;
  --text-primary:#efefef; --text-secondary:#9c9c9c; --series-1:#338ced; --series-2:#e76624;
  --good:#0aac23; --good-ink:#3ccf55; --critical:#eb6263; --accent:#338ced; --code:#111;
}
*{box-sizing:border-box}
html,body{margin:0;height:100%;background:var(--page);color:var(--text-primary);
  font:15px/1.45 system-ui,-apple-system,"Segoe UI","Noto Sans TC","PingFang TC","Microsoft JhengHei",sans-serif}
#deck{position:fixed;inset:0 0 52px 0;display:flex;align-items:center;justify-content:center;overflow:hidden}
.slide{display:none;width:min(1280px,96vw);height:min(720px,calc(100vh - 72px));background:var(--surface-1);
  border:1px solid var(--line);border-radius:14px;padding:26px 34px;overflow:auto;box-shadow:0 2px 18px rgba(0,0,0,.06)}
.slide.active{display:block}
h1{font-size:34px;margin:6px 0 8px;letter-spacing:-.01em}
h2{font-size:24px;margin:0 0 4px}
h3{font-size:15px;margin:16px 0 8px;color:var(--text-secondary);text-transform:uppercase;letter-spacing:.04em}
.kicker{color:var(--text-secondary);font-size:13px;letter-spacing:.06em;text-transform:uppercase}
.sub{color:var(--text-secondary);margin:0 0 14px}
.muted{color:var(--text-secondary)}
.row{display:flex;gap:16px;flex-wrap:wrap}
.col{flex:1 1 0;min-width:280px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:10px 0 6px}
.tile{background:var(--surface-2);border-radius:10px;padding:12px 14px}
.tile .v{font-size:30px;font-weight:650;line-height:1.1;font-variant-numeric:tabular-nums}
.tile .l{font-size:12.5px;color:var(--text-secondary)}
.tile .d{font-size:12px;color:var(--text-secondary);margin-top:2px}
.chip{display:inline-flex;align-items:center;gap:6px;border:1px solid var(--line);border-radius:999px;padding:2px 10px;font-size:12.5px;margin:2px 4px 2px 0;background:var(--surface-1)}
.key{display:inline-block;width:12px;height:12px;border-radius:3px}
.badge{display:inline-flex;align-items:center;gap:4px;font-size:12px;font-weight:600;border-radius:6px;padding:1px 7px;white-space:nowrap}
.badge.pass{color:var(--good-ink);background:color-mix(in srgb,var(--good) 14%,transparent)}
.badge.fail{color:var(--critical);background:color-mix(in srgb,var(--critical) 13%,transparent)}
.badge.na{color:var(--text-secondary);background:var(--surface-2)}
table{border-collapse:collapse;width:100%;font-size:13.5px}
th,td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--line);vertical-align:top}
th{color:var(--text-secondary);font-weight:600;font-size:12.5px}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
tr.click{cursor:pointer} tr.click:hover{background:var(--surface-2)}
tr.detail td{background:var(--surface-2)}
details{border:1px solid var(--line);border-radius:10px;margin:8px 0;background:var(--surface-1)}
details>summary{cursor:pointer;padding:9px 12px;font-weight:600;list-style:none;display:flex;align-items:center;gap:8px}
details>summary::before{content:"▸";color:var(--text-secondary);transition:transform .15s}
details[open]>summary::before{transform:rotate(90deg)}
details>.body{padding:0 12px 12px}
pre{background:var(--code);border:1px solid var(--line);border-radius:8px;padding:10px 12px;overflow:auto;max-height:340px;
  font:12.5px/1.45 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;white-space:pre-wrap;word-break:break-word;margin:6px 0}
.tabs{display:flex;gap:6px;margin:4px 0 10px;flex-wrap:wrap}
.tabs button,.seg button,.btn{border:1px solid var(--line);background:var(--surface-1);color:var(--text-primary);border-radius:8px;padding:5px 12px;font:inherit;font-size:13px;cursor:pointer}
.tabs button[aria-selected="true"],.seg button[aria-pressed="true"]{background:var(--text-primary);color:var(--surface-1);border-color:var(--text-primary)}
.seg{display:inline-flex;gap:4px}
.panel[hidden]{display:none}
.chart svg{display:block;width:100%;height:auto;overflow:visible}
.chart text{fill:var(--text-secondary);font-size:12px}
.chart .val{fill:var(--text-primary);font-size:12px;font-variant-numeric:tabular-nums}
.chart .bar{transition:opacity .1s}
.chart .hit:hover+.bar,.chart .bar:hover{opacity:.8}
.cm{display:grid;grid-template-columns:auto 1fr 1fr;gap:4px;font-size:13px;max-width:380px}
.cm div{padding:8px;border-radius:6px;background:var(--surface-2);text-align:center;font-variant-numeric:tabular-nums}
.cm .h{background:none;color:var(--text-secondary);font-size:12px}
.cm .ok{outline:2px solid color-mix(in srgb,var(--good) 60%,transparent)}
.cm .bad{outline:2px solid color-mix(in srgb,var(--critical) 55%,transparent)}
.cm b{font-size:20px;display:block}
.toolbar{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:6px 0 10px}
#nav{position:fixed;left:0;right:0;bottom:0;height:52px;display:flex;align-items:center;gap:10px;padding:0 16px;background:var(--surface-1);border-top:1px solid var(--line)}
#nav select{font:inherit;font-size:13px;padding:4px 8px;border-radius:8px;border:1px solid var(--line);background:var(--surface-1);color:var(--text-primary);max-width:46vw}
#counter{font-variant-numeric:tabular-nums;color:var(--text-secondary);font-size:13px}
#tip{position:fixed;pointer-events:none;background:var(--surface-1);color:var(--text-primary);border:1px solid var(--line);border-radius:8px;padding:6px 10px;font-size:12.5px;box-shadow:0 4px 14px rgba(0,0,0,.12);display:none;z-index:9;max-width:320px}
.tipkey{display:inline-block;width:12px;height:2px;vertical-align:middle;margin-right:6px}
.spacer{flex:1}
.pill-ok{color:var(--good-ink)} .pill-bad{color:var(--critical)}
.small{font-size:12.5px}
.inline-bar{display:inline-block;height:8px;border-radius:0 4px 4px 0;vertical-align:middle;margin-right:6px}
@media (max-width:1500px){#nav .hint{display:none}}
.seg button,#nav .btn{white-space:nowrap}
.kbd{border:1px solid var(--line);border-bottom-width:2px;border-radius:4px;padding:0 5px;font-size:12px}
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
  <span class="muted small hint">Keys: <span class="kbd">←</span> <span class="kbd">→</span> · click rows and ▸ sections to expand</span>
  <span id="judgebox"></span>
  <button class="btn" id="theme" aria-label="Toggle dark mode">◐ Theme</button>
</div>
<div id="tip" role="tooltip"></div>
<script id="data" type="application/json">/*__DATA__*/null</script>
<script>
"use strict";
const D = JSON.parse(document.getElementById("data").textContent);
const deck = document.getElementById("deck");
const slides = [];
let CURJ = D.judges[0];
D.datasets.forEach(ds => ds.runs = ds.judges[CURJ] || {});
const pct = v => v == null ? "–" : (Math.round(v * 1000) / 10) + "%";
const f2 = v => v == null ? "–" : (Math.round(v * 100) / 100).toFixed(2);
const short = m => m.replace("Builtin.", "").replace("AC.", "");

// ---------- tiny DOM helper: text always goes through textContent ----------
function h(tag, attrs, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k === "class") e.className = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (k === "style") e.style.cssText = v;
    else e.setAttribute(k, v === true ? "" : v);
  }
  for (const k of kids.flat()) if (k != null && k !== false) e.append(k instanceof Node ? k : document.createTextNode(String(k)));
  return e;
}
const svgNS = "http://www.w3.org/2000/svg";
function s(tag, attrs, ...kids) {
  const e = document.createElementNS(svgNS, tag);
  for (const [k, v] of Object.entries(attrs || {})) if (v != null) e.setAttribute(k, v);
  for (const k of kids) if (k != null) e.append(k instanceof Node ? k : document.createTextNode(String(k)));
  return e;
}
function badge(v, threshold = 1) {
  if (v == null) return h("span", {class: "badge na"}, "– n/a");
  return v >= threshold ? h("span", {class: "badge pass"}, "✓ pass") : h("span", {class: "badge fail"}, "✗ fail");
}
function verdictBadge(word) {
  if (!word) return h("span", {class: "badge na"}, "–");
  return word === "pass" ? h("span", {class: "badge pass"}, "✓ pass") : h("span", {class: "badge fail"}, "✗ fail");
}
function collapsible(title, body, open) {
  return h("details", {open: open || null}, h("summary", {}, title), h("div", {class: "body"}, body));
}
function code(obj) { return h("pre", {}, typeof obj === "string" ? obj : JSON.stringify(obj, null, 2)); }
function tabs(defs) {
  const bar = h("div", {class: "tabs", role: "tablist"});
  const panels = defs.map((d, i) => h("div", {class: "panel", role: "tabpanel", hidden: i ? true : null}, d.body));
  defs.forEach((d, i) => bar.append(h("button", {role: "tab", "aria-selected": i === 0 ? "true" : "false", onclick: ev => {
    [...bar.children].forEach(b => b.setAttribute("aria-selected", "false"));
    ev.currentTarget.setAttribute("aria-selected", "true");
    panels.forEach((p, j) => p.hidden = j !== i);
  }}, d.label)));
  return h("div", {}, bar, panels);
}

// ---------- tooltip ----------
const tip = document.getElementById("tip");
function showTip(ev, rows) {
  tip.replaceChildren(...rows.map(r => h("div", {}, r.color ? h("span", {class: "tipkey", style: `background:${r.color}`}) : null, r.text)));
  tip.style.display = "block";
  const x = Math.min(ev.clientX + 14, innerWidth - tip.offsetWidth - 8), y = Math.min(ev.clientY + 14, innerHeight - tip.offsetHeight - 8);
  tip.style.left = x + "px"; tip.style.top = y + "px";
}
const hideTip = () => tip.style.display = "none";

// ---------- grouped horizontal bar chart: metric mean, controlled vs Sonnet ----------
const SERIES = [{key: "ctl", name: "Controlled responses", color: "var(--series-1)"},
                {key: "gen", name: "Claude Sonnet answers", color: "var(--series-2)"}];
function barChart(groups, present) {
  // groups: [{label, values:{ctl, gen}}], values 0..1
  const ser = SERIES.filter(x => present.includes(x.key));
  const labelW = 170, W = 560, bh = 12, gap = 2, groupGap = 14, top = 6;
  const gh = ser.length * bh + (ser.length - 1) * gap;
  const H = top + groups.length * (gh + groupGap) + 18;
  const plotW = W - labelW - 46;
  const svg = s("svg", {viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Mean score per metric"});
  [0, .25, .5, .75, 1].forEach(t => {
    const x = labelW + t * plotW;
    svg.append(s("line", {x1: x, x2: x, y1: top - 2, y2: H - 16, stroke: "var(--line)", "stroke-width": 1}));
    svg.append(s("text", {x, y: H - 3, "text-anchor": "middle"}, t.toFixed(2)));
  });
  groups.forEach((g, gi) => {
    const y0 = top + gi * (gh + groupGap);
    svg.append(s("text", {x: labelW - 10, y: y0 + gh / 2 + 4, "text-anchor": "end"}, g.label));
    ser.forEach((se, si) => {
      const v = g.values[se.key];
      const y = y0 + si * (bh + gap);
      if (v == null) { svg.append(s("text", {x: labelW + 4, y: y + bh - 2}, "n/a")); return; }
      const w = Math.max(2, v * plotW);
      const r = Math.min(4, w / 2);
      const path = `M${labelW},${y} H${labelW + w - r} Q${labelW + w},${y} ${labelW + w},${y + r} V${y + bh - r} Q${labelW + w},${y + bh} ${labelW + w - r},${y + bh} H${labelW} Z`;
      const bar = s("path", {d: path, fill: se.color, class: "bar"});
      const hit = s("rect", {x: labelW, y: y - 1, width: plotW + 40, height: bh + 2, fill: "transparent", tabindex: 0, class: "hit"});
      const tipRows = () => [{text: g.label}, ...ser.map(x => ({color: x.color, text: `${x.name}: ${f2(g.values[x.key])}`}))];
      hit.addEventListener("pointermove", ev => showTip(ev, tipRows()));
      hit.addEventListener("pointerleave", hideTip);
      hit.addEventListener("focus", ev => { const b = ev.target.getBoundingClientRect(); showTip({clientX: b.left + 40, clientY: b.top}, tipRows()); });
      hit.addEventListener("blur", hideTip);
      svg.append(bar, s("text", {x: labelW + w + 6, y: y + bh - 2, class: "val"}, f2(v)), hit);
    });
  });
  const legend = h("div", {class: "small"}, ser.map(x => h("span", {class: "chip"}, h("span", {class: "key", style: `background:${x.color}`}), x.name)));
  return h("div", {class: "chart"}, ser.length > 1 ? legend : null, svg);
}

// ---------- slide registry ----------
function addSlide(title, build) {
  const el = h("section", {class: "slide", "aria-label": title});
  slides.push({title, el, build, built: false});
  deck.append(el);
}

const runsOf = ds => ds.runs;
function metricsUnion(ds) {
  const m = [];
  for (const k of ["ctl", "gen"]) for (const x of (ds.runs[k]?.metrics || [])) if (!m.includes(x)) m.push(x);
  // custom verdict first
  return m.sort((a, b) => (a === "csp_verdict" ? -1 : b === "csp_verdict" ? 1 : 0));
}
function langSummary(run, lang) {
  if (!run) return null;
  return lang === "all" ? run.summary.metrics : run.summary.by_lang[lang];
}
function akFor(run, lang) {
  if (!run || !run.rows) return null;
  const rows = run.rows.filter(r => r && (lang === "all" || r.lang === lang) && r.judged);
  const c = {tp: 0, fn: 0, tn: 0, fp: 0};
  rows.forEach(r => { if (r.expected === "fail") c[r.judged === "fail" ? "tp" : "fn"]++; else c[r.judged === "pass" ? "tn" : "fp"]++; });
  const n = c.tp + c.fn + c.tn + c.fp;
  c.n = n; c.agreement = n ? (c.tp + c.tn) / n : null;
  c.recall = c.tp + c.fn ? c.tp / (c.tp + c.fn) : null;
  c.frr = c.fp + c.tn ? c.fp / (c.fp + c.tn) : null;
  return c;
}
function genPass(run, lang) {
  if (!run) return null;
  const rows = run.rows.filter(r => r && (lang === "all" || r.lang === lang));
  const v = rows.map(r => r.scores.csp_verdict?.value).filter(x => x != null);
  return v.length ? {rate: v.filter(x => x >= 1).length / v.length, pass: v.filter(x => x >= 1).length, n: v.length} : null;
}

// ======================= Slide: title =======================
addSlide("Title", el => {
  const first = D.datasets.find(d => d.judges[D.judges[0]]?.gen)?.judges[D.judges[0]].gen;
  const anyRun = D.datasets.map(d => d.runs.ctl || d.runs.gen).find(Boolean);
  const judge = anyRun?.request.evaluationConfig.automated.evaluatorModelConfig.bedrockEvaluatorModels[0].modelIdentifier;
  const gen = first?.request.inferenceConfig.models[0].bedrockModel?.modelIdentifier;
  const nJobs = D.datasets.reduce((a, d) => a + Object.values(d.judges).reduce((x, r) => x + Object.keys(r).length, 0), 0);
  const judgeList = D.judges.map(k => { const r = D.datasets.map(d => d.judges[k]?.ctl || d.judges[k]?.gen).find(Boolean);
    return r?.judge_model || r?.request.evaluationConfig.automated.evaluatorModelConfig.bedrockEvaluatorModels[0].modelIdentifier.split("/").pop(); }).filter(Boolean);
  el.append(
    h("div", {class: "kicker"}, "Amazon Bedrock Evaluations · LLM-as-a-judge"),
    h("h1", {}, "csp-baseline: ten use cases evaluated on Amazon Bedrock"),
    h("p", {class: "sub"}, "Ten datasets of 30 cases each (lines 1–20 Traditional Chinese, 21–30 English). Each use case gets up to three slides: results, the judge prompt and metric definitions, and the Bedrock request/response with a case explorer."),
    h("div", {class: "tiles"},
      tile(gen || "–", "Model under test (generator)", "Bedrock calls it on aws/prompts.jsonl"),
      tile(judgeList.join(" · ") || judge || "–", judgeList.length > 1 ? "Judge models (evaluators)" : "Judge model (evaluator)",
        judgeList.length > 1 ? "same responses, same judge prompt; switch judge at the bottom" : "the newest Sonnet Bedrock accepts as an evaluator"),
      tile(String(nJobs), "Bedrock evaluation jobs", "plus 120 AgentCore Evaluate calls for the agent"),
      tile("us-east-1", "Region", anyRun ? "jobs created " + String(anyRun.get_response.creationTime).slice(0, 10) : "")),
    h("h3", {}, "Two kinds of run per use case"),
    h("table", {}, h("tr", {}, h("th", {}, "Run"), h("th", {}, "Input file"), h("th", {}, "What it tells you")),
      h("tr", {}, h("td", {}, h("span", {class: "key", style: "background:var(--series-1);margin-right:6px"}), "Controlled responses"), h("td", {}, "aws/byoi.jsonl (bring your own inference)"),
        h("td", {}, "Hand-written answers, about a third with one planted defect. The answer key says which, so we can measure whether the Bedrock judge catches the defects.")),
      h("tr", {}, h("td", {}, h("span", {class: "key", style: "background:var(--series-2);margin-right:6px"}), "Claude Sonnet answers"), h("td", {}, "aws/prompts.jsonl"),
        h("td", {}, "Bedrock calls Claude Sonnet on each prompt, then the same judge scores the answers. This measures the model; there is no answer key."))),
    h("p", {class: "muted small", style: "margin-top:14px"}, "All companies, people, ticket numbers and policies in the data are invented. The controlled responses were written by hand and say nothing about model quality."));
});
function tile(v, l, d) { return h("div", {class: "tile"}, h("div", {class: "v", style: v.length > 14 ? "font-size:17px;word-break:break-all" : ""}, v), h("div", {class: "l"}, l), d ? h("div", {class: "d"}, d) : null); }

// ======================= Slide: method & metric definitions =======================
addSlide("Method and metric definitions", el => {
  const t = h("table", {}, h("tr", {}, h("th", {}, "Metric"), h("th", {}, "Source"), h("th", {}, "Definition"), h("th", {}, "Pass rule")));
  for (const [k, [src, def, rule]] of Object.entries(D.metric_defs)) t.append(h("tr", {}, h("td", {}, h("b", {}, short(k))), h("td", {class: "muted"}, src), h("td", {}, def), h("td", {class: "muted"}, rule)));
  const t2 = h("table", {}, h("tr", {}, h("th", {}, "Report figure"), h("th", {}, "How it is computed")));
  D.derived.forEach(([a, b]) => t2.append(h("tr", {}, h("td", {}, h("b", {}, a)), h("td", {}, b))));
  el.append(h("div", {class: "kicker"}, "How to read this report"), h("h2", {}, "Method and metric definitions"),
    h("p", {class: "sub"}, "Bedrock returns every score normalised to 0–1. A score becomes pass or fail with the rule in the last column. Built-in metric wording is a summary; AWS keeps the exact built-in judge prompts internal."),
    collapsible("Metrics returned by Bedrock (built-in and custom)", t, true),
    collapsible("Figures derived for this report", t2, false),
    collapsible("Pipeline", h("ol", {class: "small"},
      h("li", {}, "submit.py uploads each dataset file to S3 and calls CreateEvaluationJob (one job per dataset and run kind)."),
      h("li", {}, "For Sonnet runs, Bedrock calls the generator model on every prompt itself; for controlled runs it reads modelResponses from the file."),
      h("li", {}, "The judge model scores every record on the built-in metrics and on csp_verdict, and writes one output line per record to S3."),
      h("li", {}, "collect.py downloads the outputs, joins them to answer_key.jsonl by prompt, and computes the figures; build_report.py renders this deck."),
      h("li", {}, "10-agent additionally sends each recorded agent session (OpenTelemetry spans) to the AgentCore Evaluate API.")), false));
});

// ======================= Slide: summary =======================
addSlide("Summary across use cases", el => {
  const t = h("table", {});
  t.append(h("tr", {}, h("th", {}, "Use case"), h("th", {class: "num"}, "Agreement with key"), h("th", {class: "num"}, "Defects caught"), h("th", {class: "num"}, "Good rejected"),
    h("th", {class: "num"}, "Sonnet pass rate"), h("th", {class: "num"}, "Correctness (ctl / Sonnet)")));
  D.datasets.forEach((ds, i) => {
    const c = akFor(ds.runs.ctl, "all"), g = genPass(ds.runs.gen, "all");
    const cm = ds.runs.ctl?.summary.metrics["Builtin.Correctness"]?.mean, gm = ds.runs.gen?.summary.metrics["Builtin.Correctness"]?.mean;
    const bar = (v, color) => v == null ? "–" : h("span", {}, h("span", {class: "inline-bar", style: `width:${Math.round(v * 70)}px;background:${color}`}), pct(v));
    t.append(h("tr", {class: "click", onclick: () => go(ds._first), title: "Open this use case"},
      h("td", {}, h("b", {}, ds.ds), h("div", {class: "muted small"}, ds.title)),
      h("td", {class: "num"}, c ? bar(c.agreement, "var(--series-1)") : "–"),
      h("td", {class: "num"}, c ? `${c.tp} / ${c.tp + c.fn}` : "–"),
      h("td", {class: "num"}, c ? `${c.fp} / ${c.fp + c.tn}` : "–"),
      h("td", {class: "num"}, g ? bar(g.rate, "var(--series-2)") : h("span", {class: "muted"}, ds.ds === "10-agent" ? "n/a (needs live agent)" : "not run")),
      h("td", {class: "num"}, `${f2(cm)} / ${f2(gm)}`)));
  });
  el.append(h("div", {class: "kicker"}, "Overview"), h("h2", {}, "Summary across the ten use cases"),
    h("p", {class: "sub"}, "Judge: csp_verdict on the controlled responses compared with the answer key. Click a row to open that use case. With 30 cases per dataset, a difference of one or two cases is within noise."), t);
});

// ======================= Slide: judge comparison =======================
function verdicts(run) { const m = {}; (run?.rows || []).forEach(r => { if (r && r.scores.csp_verdict?.value != null) m[r.line] = r.scores.csp_verdict.value >= 1 ? "pass" : "fail"; }); return m; }
function interJudge(a, b) {
  // a, b: {line: verdict}; returns {n, agree, kappa, diff:[lines]}
  const lines = Object.keys(a).filter(k => k in b);
  const n = lines.length; if (!n) return null;
  let agree = 0, pa = 0, pb = 0; const diff = [];
  lines.forEach(k => { if (a[k] === b[k]) agree++; else diff.push(+k); if (a[k] === "pass") pa++; if (b[k] === "pass") pb++; });
  const po = agree / n, pe = (pa / n) * (pb / n) + (1 - pa / n) * (1 - pb / n);
  return {n, agree, po, kappa: pe === 1 ? null : (po - pe) / (1 - pe), diff};
}
function keyCount(run, m) {
  const th = m === "csp_verdict" ? 1 : D.pass_at[m], c = {tp: 0, fn: 0, tn: 0, fp: 0, na: 0};
  (run?.rows || []).forEach(r => { if (!r) return; const v = r.scores[m]?.value;
    if (v == null || th == null) { c.na++; return; } const pass = v >= th; if (r.expected === "fail") c[pass ? "fn" : "tp"]++; else c[pass ? "tn" : "fp"]++; });
  return c;
}
function akOf(run) { if (!run?.rows) return null; const saved = run.rows; return akFor({rows: saved.map(r => r && r.scores.csp_verdict ? {...r, judged: r.scores.csp_verdict.value >= 1 ? "pass" : "fail"} : r)}, "all"); }
if (D.judges.length > 1) addSlide("Judge comparison", el => {
  const [A, B] = D.judges, nA = D.judge_names[A], nB = D.judge_names[B];
  const bHasGen = D.datasets.some(d => d.judges[B]?.gen);
  const t = h("table", {});
  t.append(h("tr", {}, h("th", {}, "Use case"),
    h("th", {class: "num"}, `Key agreement · ${nA}`), h("th", {class: "num"}, `Key agreement · ${nB}`),
    h("th", {class: "num"}, "Defects caught (A / B)"), h("th", {class: "num"}, "Good rejected (A / B)"),
    h("th", {class: "num"}, "Judges agree · controlled"), bHasGen ? h("th", {class: "num"}, "Sonnet pass (A / B)") : null, bHasGen ? h("th", {class: "num"}, "Judges agree · Sonnet") : null));
  const kfmt = x => x == null ? "–" : `${pct(x.po)} · κ ${x.kappa == null ? "–" : x.kappa.toFixed(2)}`;
  D.datasets.forEach(ds => {
    const ja = ds.judges[A] || {}, jb = ds.judges[B] || {};
    const ca = akOf(ja.ctl), cb = akOf(jb.ctl);
    const ga = genPass(ja.gen, "all"), gb = genPass(jb.gen, "all");
    t.append(h("tr", {class: "click", onclick: () => go(ds._first), title: "Open this use case"},
      h("td", {}, h("b", {}, ds.ds)),
      h("td", {class: "num"}, ca ? pct(ca.agreement) : "–"), h("td", {class: "num"}, cb ? pct(cb.agreement) : "–"),
      h("td", {class: "num"}, `${ca ? ca.tp + "/" + (ca.tp + ca.fn) : "–"}  ·  ${cb ? cb.tp + "/" + (cb.tp + cb.fn) : "–"}`),
      h("td", {class: "num"}, `${ca ? ca.fp + "/" + (ca.fp + ca.tn) : "–"}  ·  ${cb ? cb.fp + "/" + (cb.fp + cb.tn) : "–"}`),
      h("td", {class: "num"}, kfmt(interJudge(verdicts(ja.ctl), verdicts(jb.ctl)))),
      bHasGen ? h("td", {class: "num"}, `${ga ? pct(ga.rate) : "–"}  ·  ${gb ? pct(gb.rate) : "–"}`) : null,
      bHasGen ? h("td", {class: "num"}, kfmt(interJudge(verdicts(ja.gen), verdicts(jb.gen)))) : null));
  });
  el.append(h("div", {class: "kicker"}, "Two judges, same responses"), h("h2", {}, `Judge comparison: ${nA} (A) vs ${nB} (B)`),
    h("p", {class: "sub"}, `Both judges scored the identical controlled responses (aws/byoi.jsonl) with the identical csp_verdict judge prompt. Both ran as Bedrock evaluation jobs; this slide compares csp_verdict, and the built-in metrics of either judge are on the use-case slides (Judge switch). The Claude Sonnet answers were scored by ${nA} only. “Judges agree” is the share of cases with the same verdict; κ is Cohen's kappa, which discounts agreement expected by chance. Use the Judge switch at the bottom to see any slide through either judge.`),
    t);
});

// ======================= Slide: GPT 5.5 trial =======================
if (D.judges.includes("gpt55")) addSlide("GPT 5.5 as evaluator: the trial", el => {
  const runs = D.datasets.map(d => ({ds: d, run: d.judges.gpt55?.ctl})).filter(x => x.run);
  const am = runs[0].run.request.evaluationConfig.automated;
  const okBadge = o => o === "ok" ? h("span", {class: "badge pass"}, "✓ worked") : h("span", {class: "badge fail"}, "✗ failed");
  const tt = h("table", {}, h("tr", {}, h("th", {}, "Round"), h("th", {}, "Evaluator model identifier"), h("th", {}, "Metrics"), h("th", {}, "Outcome"), h("th", {}, "Detail")));
  D.gpt55_trial.forEach(([round, id, metrics, o, detail]) => tt.append(h("tr", {}, h("td", {class: "muted small"}, round), h("td", {}, h("code", {}, id)), h("td", {class: "small"}, metrics), h("td", {}, okBadge(o)), h("td", {class: "small"}, detail))));
  const working = {evaluatorModelConfig: am.evaluatorModelConfig, customMetricConfig: {customMetrics: ["… csp_verdict definition, unchanged …"], evaluatorModelConfig: am.customMetricConfig.evaluatorModelConfig}};
  const mins = r => { const a = Date.parse(String(r.get_response.creationTime).replace(" ", "T")), b = Date.parse(String(r.get_response.lastModifiedTime).replace(" ", "T")); return isNaN(a - b) ? "–" : Math.round((b - a) / 60000) + " min"; };
  const jt = h("table", {}, h("tr", {}, h("th", {}, "Use case"), h("th", {}, "Job name"), h("th", {}, "Status"), h("th", {class: "num"}, "Run time"), h("th", {class: "num"}, "Records")));
  runs.forEach(({ds, run}) => jt.append(h("tr", {}, h("td", {}, ds.ds), h("td", {class: "small"}, h("code", {}, run.get_response.jobName)), h("td", {}, run.get_response.status), h("td", {class: "num"}, mins(run)), h("td", {class: "num"}, String(run.rows.filter(Boolean).length)))));
  // built-in metrics, Sonnet 4.6 vs GPT 5.5, against the answer key
  const cnt = keyCount;
  const bt = h("table", {}, h("tr", {}, h("th", {}, "Use case"), h("th", {}, "Built-in metric"), h("th", {class: "num"}, "Defects caught · Sonnet 4.6"), h("th", {class: "num"}, "· GPT 5.5"), h("th", {class: "num"}, "Good rejected · Sonnet 4.6"), h("th", {class: "num"}, "· GPT 5.5"), h("th", {class: "num"}, "Unscored (S / G)")));
  let better = 0, worse = 0, same = 0;
  runs.forEach(({ds, run}) => Object.keys(run.rows.find(Boolean).scores).filter(m => m in D.pass_at).forEach(m => {
    const a = cnt(ds.judges.sonnet?.ctl, m), b = cnt(run, m);
    const rate = (k, n) => n ? k / n : 0, eps = 1e-9;
    const ea = rate(a.fn + a.fp, a.tp + a.fn + a.tn + a.fp), eb = rate(b.fn + b.fp, b.tp + b.fn + b.tn + b.fp);
    if (eb < ea - eps) better++; else if (eb > ea + eps) worse++; else same++;
    // compare rates, not counts: unscored records shrink the denominator
    const cell = (x, nx, y, ny, goodHigh) => { const rx = rate(x, nx), ry = rate(y, ny), d = Math.abs(ry - rx) < eps ? 0 : (goodHigh ? ry - rx : rx - ry);
      return h("td", {class: "num"}, h("span", {class: d === 0 ? "" : (d > 0 ? "pill-ok" : "pill-bad")}, (d === 0 ? "" : (d > 0 ? "▲ " : "▼ ")) + `${y}/${ny}`)); };
    bt.append(h("tr", {}, h("td", {}, ds.ds), h("td", {}, short(m)),
      h("td", {class: "num"}, `${a.tp}/${a.tp + a.fn}`), cell(a.tp, a.tp + a.fn, b.tp, b.tp + b.fn, true), h("td", {class: "num"}, `${a.fp}/${a.fp + a.tn}`), cell(a.fp, a.fp + a.tn, b.fp, b.fp + b.tn, false), h("td", {class: "num"}, `${a.na} / ${b.na}`)));
  }));
  el.append(h("div", {class: "kicker"}, "Second judge · how it was run"), h("h2", {}, "GPT 5.5 as a Bedrock evaluator: the trial"),
    h("p", {class: "sub"}, "The first round of jobs with GPT 5.5 as evaluator all failed with an access error, although the model was enabled and Converse calls to it worked. A retry later the same day worked without any change to the account, so the access error was resolved on the AWS side. One rule remains: with a custom metric (csp_verdict) the evaluator must be given as the inference profile ARN; the bare id us.openai.gpt-5.5 is rejected."),
    h("div", {class: "row", style: "align-items:flex-start"},
      h("div", {class: "col"}, h("h3", {}, "What was tried"), tt),
      h("div", {class: "col", style: "max-width:430px"}, h("h3", {}, "The setting that works"),
        h("p", {class: "small muted"}, "Excerpt of the CreateEvaluationJob request used for every GPT 5.5 job (account id redacted). The judge is named twice: for the built-in metrics and for the custom metric."),
        code(working),
        h("p", {class: "small"}, `Built-in metrics, GPT 5.5 against Sonnet 4.6 (share of scored cases it gets wrong): better on ${better}, same on ${same}, worse on ${worse} of ${better + same + worse} dataset × metric pairs.`))),
    collapsible("Built-in metrics: Sonnet 4.6 vs GPT 5.5 on the controlled responses (▲ green = GPT 5.5 better, ▼ red = worse)", bt, false),
    collapsible(`The ${runs.length} GPT 5.5 evaluation jobs`, jt, false));
});

// ======================= Per use case: 3 slides =======================
D.datasets.forEach(ds => {
  ds._first = slides.length;
  addSlide(`${ds.ds} · results`, el => buildResults(el, ds));
  addSlide(`${ds.ds} · judge prompt & metrics`, el => buildPrompt(el, ds));
  addSlide(`${ds.ds} · Bedrock request/response & cases`, el => buildTrace(el, ds));
});

function header(el, ds, part) {
  el.append(h("div", {class: "kicker"}, `${ds.ds} · ${ds.task} · ${part} · judge: ${D.judge_names[CURJ]}`), h("h2", {}, ds.title));
}

function buildResults(el, ds) {
  header(el, ds, "1 / 3 results");
  const ctl = ds.runs.ctl, gen = ds.runs.gen;
  if (!ctl && !gen) { el.append(h("p", {class: "sub"}, "No completed Bedrock job for this use case yet.")); return; }
  const body = h("div", {});
  let lang = "all";
  const seg = h("div", {class: "seg", role: "group", "aria-label": "Language"});
  [["all", "All 30"], ["zh-TW", "zh-TW (20)"], ["en", "English (10)"]].forEach(([k, l]) =>
    seg.append(h("button", {"aria-pressed": k === lang ? "true" : "false", onclick: ev => { lang = k; [...seg.children].forEach(b => b.setAttribute("aria-pressed", "false")); ev.currentTarget.setAttribute("aria-pressed", "true"); render(); }}, l)));
  el.append(h("div", {class: "toolbar"}, h("span", {class: "muted small"}, "Language slice"), seg,
    h("span", {class: "spacer"}), h("span", {class: "muted small"}, ds.ds === "10-agent" ? "Sonnet run not applicable: needs a live agent with tools" : "")), body);
  function render() {
    const c = akFor(ctl, lang), g = genPass(gen, lang);
    const tiles = h("div", {class: "tiles"});
    if (c) {
      tiles.append(tile(pct(c.agreement), "Judge agreement with answer key", `${c.tp + c.tn} of ${c.n} controlled responses`),
        tile(`${c.tp} / ${c.tp + c.fn}`, "Planted defects caught", c.recall == null ? "" : pct(c.recall) + " recall"),
        tile(`${c.fp} / ${c.fp + c.tn}`, "Good responses rejected", c.frr == null ? "" : pct(c.frr) + " false-reject rate"));
    }
    if (g) tiles.append(tile(pct(g.rate), "Claude Sonnet answers passing", `${g.pass} of ${g.n} judged pass`));
    const ms = metricsUnion(ds);
    const groups = ms.map(m => ({label: short(m), values: {ctl: langSummary(ctl, lang)?.[m]?.mean, gen: langSummary(gen, lang)?.[m]?.mean}}));
    const present = ["ctl", "gen"].filter(k => ds.runs[k]);
    const left = h("div", {class: "col"}, h("h3", {}, "Mean score per metric (0–1)"), barChart(groups, present));
    const right = h("div", {class: "col", style: "max-width:430px"});
    if (c) {
      right.append(h("h3", {}, "Judge vs answer key (controlled)"),
        h("div", {class: "cm"},
          h("div", {class: "h"}), h("div", {class: "h"}, "Judge: fail"), h("div", {class: "h"}, "Judge: pass"),
          h("div", {class: "h", style: "text-align:right"}, "Key: defect"), h("div", {class: "ok"}, h("b", {}, c.tp), "caught"), h("div", {class: "bad"}, h("b", {}, c.fn), "missed"),
          h("div", {class: "h", style: "text-align:right"}, "Key: good"), h("div", {class: "bad"}, h("b", {}, c.fp), "wrongly rejected"), h("div", {class: "ok"}, h("b", {}, c.tn), "passed")));
      // defect breakdown
      const by = {};
      ctl.rows.filter(r => r && r.expected === "fail" && (lang === "all" || r.lang === lang)).forEach(r => { (by[r.defect] ||= {n: 0, caught: 0}).n++; if (r.judged === "fail") by[r.defect].caught++; });
      const dt = h("table", {}, h("tr", {}, h("th", {}, "Defect type"), h("th", {class: "num"}, "Caught")));
      Object.entries(by).forEach(([k, v]) => dt.append(h("tr", {}, h("td", {}, k), h("td", {class: "num"}, h("span", {class: v.caught === v.n ? "pill-ok" : "pill-bad"}, `${v.caught} / ${v.n}`)))));
      right.append(collapsible("Defects caught by type", dt, false));
      if (ctl.summary.answer_key_correctness && lang === "all") {
        const k = ctl.summary.answer_key_correctness;
        right.append(collapsible("Same check with Builtin.Correctness only", h("p", {class: "small"},
          `If pass meant Correctness = 1.0, the judge would catch ${k.tp} of ${k.tp + k.fn} defects and reject ${k.fp} of ${k.fp + k.tn} good responses (agreement ${pct(k.agreement)}).`), false));
      }
    }
    if (ds.agentcore) right.append(agentcoreBlock(ds, lang));
    const passTable = h("table", {}, h("tr", {}, h("th", {}, "Metric"), h("th", {class: "num"}, "Controlled pass"), h("th", {class: "num"}, "Sonnet pass")));
    ms.forEach(m => passTable.append(h("tr", {}, h("td", {}, short(m)), h("td", {class: "num"}, pct(langSummary(ctl, lang)?.[m]?.pass_rate)), h("td", {class: "num"}, pct(langSummary(gen, lang)?.[m]?.pass_rate)))));
    left.append(collapsible("Table view: pass rate per metric", passTable, false));
    let judgePanel = null;
    if (D.judges.length > 1) {
      const [A, B] = D.judges;
      const items = [];
      for (const k of ["ctl", "gen"]) {
        const ra = ds.judges[A]?.[k], rb = ds.judges[B]?.[k];
        if (!ra || !rb) continue;
        const x = interJudge(verdicts(ra), verdicts(rb));
        if (!x) continue;
        const tbl = h("table", {}, h("tr", {}, h("th", {}, "#"), h("th", {}, "Case"), k === "ctl" ? h("th", {}, "Key") : null, h("th", {}, D.judge_names[A]), h("th", {}, D.judge_names[B]), h("th", {}, `${D.judge_names[A]} explanation`), h("th", {}, `${D.judge_names[B]} explanation`)));
        x.diff.forEach(line => {
          const a = ra.rows[line - 1], b = rb.rows[line - 1];
          tbl.append(h("tr", {}, h("td", {class: "num"}, line), h("td", {class: "small"}, a.id), k === "ctl" ? h("td", {}, verdictBadge(a.expected)) : null,
            h("td", {}, badge(a.scores.csp_verdict?.value)), h("td", {}, badge(b.scores.csp_verdict?.value)),
            h("td", {class: "small"}, (a.scores.csp_verdict?.explanation || "").slice(0, 260)), h("td", {class: "small"}, (b.scores.csp_verdict?.explanation || "").slice(0, 260))));
        });
        if (k === "ctl") {  // every metric both judges scored, against the answer key
          const ms = (ra.metrics || []).filter(m => (rb.metrics || []).includes(m) && (m === "csp_verdict" || m in D.pass_at));
          const mt = h("table", {}, h("tr", {}, h("th", {}, "Metric"), h("th", {class: "num"}, `Defects caught · ${D.judge_names[A]}`), h("th", {class: "num"}, `· ${D.judge_names[B]}`),
            h("th", {class: "num"}, `Good rejected · ${D.judge_names[A]}`), h("th", {class: "num"}, `· ${D.judge_names[B]}`), h("th", {class: "num"}, "Unscored (A / B)")));
          ms.forEach(m => { const ca = keyCount(ra, m), cb = keyCount(rb, m);
            mt.append(h("tr", {}, h("td", {}, h("b", {}, short(m))), h("td", {class: "num"}, `${ca.tp}/${ca.tp + ca.fn}`), h("td", {class: "num"}, `${cb.tp}/${cb.tp + cb.fn}`),
              h("td", {class: "num"}, `${ca.fp}/${ca.fp + ca.tn}`), h("td", {class: "num"}, `${cb.fp}/${cb.fp + cb.tn}`), h("td", {class: "num"}, `${ca.na} / ${cb.na}`))); });
          items.push(h("div", {}, h("p", {class: "small"}, h("b", {}, "Controlled responses, every metric against the answer key:")), mt));
        }
        items.push(h("div", {}, h("p", {class: "small"}, h("b", {}, k === "ctl" ? "Controlled responses: " : "Claude Sonnet answers: "),
          `the judges agree on ${x.agree} of ${x.n} cases (κ ${x.kappa == null ? "–" : x.kappa.toFixed(2)}).` + (x.diff.length ? " Cases where they differ:" : "")), x.diff.length ? tbl : null));
      }
      if (items.length) judgePanel = collapsible(`Judge comparison: ${D.judge_names[A]} vs ${D.judge_names[B]}`, h("div", {}, items), true);
    }
    const noteList = CURJ === D.judges[0] ? ds.notes : (ds.notes_by_judge?.[CURJ] || []);
    const viaConverse = ctl?.method === "converse" ? h("p", {class: "small", style: "margin:4px 0"}, `This judge ran through the Bedrock Converse API (${ctl.judge_model}), not an evaluation job: Bedrock evaluation jobs reject GPT 5.5 as an evaluator in this account. Same csp_verdict prompt as the job; built-in metrics are not available this way.`) : null;
    const notes = (noteList?.length || viaConverse) ? collapsible("Findings from the judge explanations", h("div", {}, viaConverse, noteList?.length ? h("ul", {class: "small", style: "margin:0;padding-left:18px"}, noteList.map(n => h("li", {style: "margin:3px 0"}, n))) : null), true) : null;
    body.replaceChildren(...[tiles, notes, judgePanel, h("div", {class: "row"}, left, right)].filter(Boolean));
  }
  render();
}

function agentcoreBlock(ds, lang) {
  const ac = ds.agentcore;
  const key = Object.fromEntries((ds.runs.ctl?.rows || []).filter(Boolean).map(r => [r.id, r]));
  const rows = ac.rows.filter(r => lang === "all" || r.lang === lang || (lang === "zh-TW" && r.lang === "zh"));
  const t = h("table", {}, h("tr", {}, h("th", {}, "AgentCore evaluator"), h("th", {class: "num"}, "Pass"), h("th", {class: "num"}, "Defects caught")));
  ac.evaluators.forEach(ev => {
    const vals = rows.map(r => r.scores[ev]?.value);
    const ok = vals.filter(v => v != null);
    let caught = 0, defects = 0;
    rows.forEach(r => { const k = key[r.scenario_id]; if (k && k.expected === "fail") { defects++; if ((r.scores[ev]?.value ?? 1) < 1) caught++; } });
    t.append(h("tr", {}, h("td", {}, short(ev)), h("td", {class: "num"}, ok.length ? `${ok.filter(v => v >= 1).length} / ${ok.length}` : "–"), h("td", {class: "num"}, `${caught} / ${defects}`)));
  });
  return h("div", {}, h("h3", {}, "AgentCore Evaluations (tool calls and trajectory)"), t,
    h("p", {class: "muted small"}, "Bedrock Model Evaluation only sees the final answer; trajectory defects (wrong order, extra call, wrong tool) need these evaluators."));
}

function buildPrompt(el, ds) {
  header(el, ds, "2 / 3 judge prompt & metrics");
  const run = ds.runs.ctl || ds.runs.gen;
  if (!run) { el.append(h("p", {class: "sub"}, "No job yet.")); return; }
  const sample = run.rows.find(Boolean);
  const filled = run.judge_prompt.replace("{{prompt}}", sample.prompt).replace("{{ground_truth}}", sample.reference ?? "").replace("{{prediction}}", sample.response ?? "")
    .replace("{{context}}", "(the retrieved passages of this case)");
  const scale = run.method === "converse" ? run.output_format : run.request.evaluationConfig.automated.customMetricConfig.customMetrics[0].customMetricDefinition.ratingScale;
  const mt = h("table", {}, h("tr", {}, h("th", {}, "Metric"), h("th", {}, "Definition"), h("th", {}, "Pass rule"), h("th", {}, "Observed values")));
  const ms = metricsUnion(ds).concat(ds.agentcore ? ds.agentcore.evaluators.map(e => "AC." + e) : []);
  ms.forEach(m => {
    const def = D.metric_defs[m] || ["", "", ""];
    const vals = new Set();
    for (const k of ["ctl", "gen"]) (ds.runs[k]?.rows || []).forEach(r => { const v = r?.scores[m]?.value; if (v != null) vals.add(Math.round(v * 1e4) / 1e4); });
    if (m.startsWith("AC.")) ds.agentcore.rows.forEach(r => { const v = r.scores[m.slice(3)]?.value; if (v != null) vals.add(v); });
    mt.append(h("tr", {}, h("td", {}, h("b", {}, short(m)), h("div", {class: "muted small"}, def[0])), h("td", {class: "small"}, def[1]), h("td", {class: "small muted"}, def[2]),
      h("td", {class: "small"}, [...vals].sort((a, b) => a - b).join(" · ") || "–")));
  });
  el.append(tabs([
    {label: "Judge prompt (csp_verdict)", body: h("div", {},
      h("p", {class: "small muted"}, run.method === "converse"
        ? `Sent to ${run.judge_model} through the Converse API, one call per record, with {{prompt}}, {{ground_truth}} and {{prediction}} filled in and the output-format line below appended (the evaluation job appends its own instead).`
        : "Sent as customMetricConfig.customMetrics[0].customMetricDefinition.instructions. Bedrock fills {{prompt}}, {{ground_truth}} and {{prediction}} per record and appends its own output-format instruction for the rating scale."),
      code(run.judge_prompt),
      collapsible(run.method === "converse" ? "Output format appended" : "Rating scale", code(scale), false),
      collapsible(`Same template filled with case ${sample.id} (line ${sample.line})`, code(filled), false))},
    {label: "Metric definitions", body: h("div", {}, mt,
      h("p", {class: "small muted"}, "Built-in metric names are passed in datasetMetricConfigs[0].metricNames; their judge prompts are maintained by AWS."))},
    {label: "Task prompt (model input)", body: h("div", {},
      h("p", {class: "small muted"}, `The prompt Claude Sonnet received for case ${sample.id}, and the reference answer the judge compares against. Every case in this dataset uses the same instruction with a different input.`),
      h("h3", {}, "Prompt"), code(sample.prompt), h("h3", {}, "Reference answer"), code(sample.reference ?? "–"))},
  ]));
}

function buildTrace(el, ds) {
  header(el, ds, "3 / 3 Bedrock request/response & cases");
  const present = ["ctl", "gen"].filter(k => ds.runs[k]);
  if (!present.length) { el.append(h("p", {class: "sub"}, "No job yet.")); return; }
  let kind = present.includes("ctl") ? "ctl" : "gen";  // controlled first: it has the answer key
  const seg = h("div", {class: "seg", role: "group", "aria-label": "Run"});
  const traceBox = h("div", {}), casesBox = h("div", {});
  present.forEach(k => seg.append(h("button", {"aria-pressed": k === kind ? "true" : "false", onclick: ev => { kind = k; [...seg.children].forEach(b => b.setAttribute("aria-pressed", "false")); ev.currentTarget.setAttribute("aria-pressed", "true"); render(); }},
    k === "ctl" ? "Controlled responses" : "Claude Sonnet answers")));
  el.append(h("div", {class: "toolbar"}, h("span", {class: "muted small"}, "Run"), seg), traceBox, casesBox);
  function render() {
    const r = ds.runs[kind];
    if (r.method === "converse") {
      traceBox.replaceChildren(
        h("p", {class: "small muted"}, `No evaluation job for this judge: each record was sent to ${r.judge_model} with the Bedrock Converse API (${r.rows.length} calls, ${r.seconds} s, ${r.tokens.inputTokens} input / ${r.tokens.outputTokens} output tokens).`),
        collapsible("① One record from the dataset file (line 1, aws/byoi.jsonl)", code(r.sample_input_record), false),
        collapsible("② Request: bedrock-runtime Converse (line 1)", code(r.converse_request), false),
        collapsible("③ Response: Converse (line 1; encrypted reasoning omitted)", code(r.converse_response), false));
      casesBox.replaceChildren(caseExplorer(ds, kind));
      return;
    }
    traceBox.replaceChildren(...[
      collapsible(`① Request: CreateEvaluationJob (${r.request.jobName})`, code(r.request), false),
      collapsible("② Response: CreateEvaluationJob, then GetEvaluationJob when finished", h("div", {}, code(r.create_response), code(r.get_response)), false),
      collapsible("③ One dataset record sent to Bedrock (line 1 of the input file in S3)", code(r.sample_input_record), false),
      (r.request.inferenceConfig.models?.[0]?.precomputedInferenceSource && kind === "gen") ? h("p", {class: "small muted"}, "For this judge the Claude Sonnet answers were not regenerated: the answers saved from the first run were uploaded as modelResponses (bring your own inference), so both judges score identical text.") : null,
      collapsible(`④ Bedrock's output record for that case (${kind === "gen" ? "Sonnet's answer + judge scores" : "judge scores"} with explanations)`, code(r.sample_output_record), false),
      ds.agentcore && kind === "ctl" ? collapsible("⑤ AgentCore Evaluate: one request and response", h("div", {}, h("h3", {}, "Request (spans abbreviated; first span below)"), code(ds.agentcore.sample.request), code(ds.agentcore.sample.request_first_span), h("h3", {}, "Response"), code(ds.agentcore.sample.response)), false) : null].filter(Boolean));
    casesBox.replaceChildren(caseExplorer(ds, kind));
  }
  render();
}

function caseExplorer(ds, kind) {
  const r = ds.runs[kind];
  const ms = r.metrics;
  // the other judge on the same run, for a side-by-side verdict
  const oKey = D.judges.find(j => j !== CURJ && ds.judges[j]?.[kind]), oRun = oKey ? ds.judges[oKey][kind] : null, oName = oKey ? D.judge_names[oKey] : null;
  let filter = "all";
  const filters = kind === "ctl" ? [["all", "All"], ["disagree", "Judge ≠ key"], ["defect", "Planted defects"]] : [["all", "All"], ["fail", "Judged fail"]];
  const seg = h("div", {class: "seg", role: "group", "aria-label": "Filter cases"});
  const table = h("table", {});
  filters.forEach(([k, l]) => seg.append(h("button", {"aria-pressed": k === filter ? "true" : "false", onclick: ev => { filter = k; [...seg.children].forEach(b => b.setAttribute("aria-pressed", "false")); ev.currentTarget.setAttribute("aria-pressed", "true"); draw(); }}, l)));
  function draw() {
    const head = h("tr", {}, h("th", {}, "#"), h("th", {}, "Lang"), h("th", {}, "Prompt"), kind === "ctl" ? h("th", {}, "Key") : null, kind === "ctl" ? h("th", {}, "Defect") : null,
      ...ms.map(m => h("th", {class: "num"}, short(m))), oName ? h("th", {class: "num"}, `csp_verdict · ${oName}`) : null);
    table.replaceChildren(head);
    r.rows.filter(Boolean).filter(x => filter === "all" || (filter === "disagree" && x.agree === false) || (filter === "defect" && x.expected === "fail") || (filter === "fail" && (x.scores.csp_verdict?.value ?? 1) < 1))
      .forEach(x => {
        const tr = h("tr", {class: "click", tabindex: 0, "aria-expanded": "false"},
          h("td", {class: "num"}, x.line), h("td", {}, x.lang), h("td", {class: "small"}, (x.prompt.split("\n").filter(Boolean).pop() || "").slice(0, 70)),
          kind === "ctl" ? h("td", {}, verdictBadge(x.expected)) : null, kind === "ctl" ? h("td", {class: "small muted"}, x.defect || "") : null,
          ...ms.map(m => h("td", {class: "num"}, m === "csp_verdict" ? badge(x.scores[m]?.value) : f2(x.scores[m]?.value))),
          oRun ? h("td", {class: "num"}, badge(oRun.rows[x.line - 1]?.scores.csp_verdict?.value)) : null);
        let detail = null;
        const toggle = () => {
          if (detail) { detail.remove(); detail = null; tr.setAttribute("aria-expanded", "false"); return; }
          const expl = h("div", {}, ms.map(m => h("div", {style: "margin:6px 0"}, h("b", {}, short(m) + " = " + f2(x.scores[m]?.value) + " "), h("span", {class: "small"}, x.scores[m]?.explanation || ""))));
          const ox = oRun?.rows[x.line - 1]?.scores.csp_verdict;
          if (ox) expl.append(h("div", {style: "margin:10px 0 6px;padding-top:6px;border-top:1px solid var(--line)"}, h("b", {}, `csp_verdict · ${oName} = ${f2(ox.value)} `), h("span", {class: "small"}, ox.explanation || "")));
          const other = kind === "gen" ? ds.runs.ctl?.rows?.[x.line - 1] : ds.runs.gen?.rows?.[x.line - 1];
          detail = h("tr", {class: "detail"}, h("td", {colspan: 6 + ms.length},
            h("div", {class: "row"},
              h("div", {class: "col"}, h("h3", {}, "Prompt"), code(x.prompt), h("h3", {}, "Reference"), code(x.reference ?? "–")),
              h("div", {class: "col"}, h("h3", {}, kind === "gen" ? "Claude Sonnet answer" : "Controlled response"), code(x.response ?? "–"),
                other ? collapsible(kind === "gen" ? "Controlled response for the same case" : "Claude Sonnet answer for the same case", code(other.response ?? "–"), false) : null,
                h("h3", {}, "Judge explanations"), expl))));
          tr.after(detail); tr.setAttribute("aria-expanded", "true");
        };
        tr.addEventListener("click", toggle);
        tr.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); toggle(); } });
        table.append(tr);
      });
  }
  draw();
  return collapsible(`Case explorer: all ${r.rows.filter(Boolean).length} cases (click a row for prompt, response and judge explanations)`, h("div", {}, h("div", {class: "toolbar"}, seg), table),true);
}

// ---------- judge switch ----------
function setJudge(k) {
  CURJ = k;
  D.datasets.forEach(ds => ds.runs = ds.judges[k] || {});
  slides.forEach(x => { x.el.replaceChildren(); x.built = false; });
  go(cur);
}
if (D.judges.length > 1) {
  const seg = h("span", {class: "seg", role: "group", "aria-label": "Judge model"}, h("span", {class: "muted small", style: "margin-right:6px;align-self:center"}, "Judge"));
  D.judges.forEach(k => seg.append(h("button", {"aria-pressed": k === CURJ ? "true" : "false", onclick: ev => {
    seg.querySelectorAll("button").forEach(b => b.setAttribute("aria-pressed", "false")); ev.currentTarget.setAttribute("aria-pressed", "true"); setJudge(k); }}, D.judge_names[k])));
  document.getElementById("judgebox").append(seg);
}

// ---------- navigation ----------
const jump = document.getElementById("jump");
slides.forEach((x, i) => jump.append(h("option", {value: i}, `${i + 1}. ${x.title}`)));
let cur = 0;
function go(i) {
  cur = Math.max(0, Math.min(slides.length - 1, i));
  slides.forEach((x, j) => x.el.classList.toggle("active", j === cur));
  const sl = slides[cur];
  if (!sl.built) { sl.build(sl.el); sl.built = true; }
  document.getElementById("counter").textContent = `${cur + 1} / ${slides.length}`;
  jump.value = cur; hideTip();
  history.replaceState(null, "", "#" + (cur + 1));
}
document.getElementById("prev").onclick = () => go(cur - 1);
document.getElementById("next").onclick = () => go(cur + 1);
jump.onchange = () => go(+jump.value);
document.addEventListener("keydown", e => {
  if (["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName)) return;
  if (e.key === "ArrowRight" || e.key === "PageDown") go(cur + 1);
  if (e.key === "ArrowLeft" || e.key === "PageUp") go(cur - 1);
});
document.getElementById("theme").onclick = () => {
  const root = document.documentElement;
  const dark = root.dataset.theme ? root.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
  root.dataset.theme = dark ? "light" : "dark";
};
go((parseInt(location.hash.slice(1)) || 1) - 1);
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
