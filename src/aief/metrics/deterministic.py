"""Deterministic metrics: free, repeatable, safe to use as blocking gates."""
from __future__ import annotations

import ast
import json
import re
from typing import Any

from . import Score, metric
from .text import normalize

# ---------- parsing helpers -------------------------------------------------

_FENCE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.S)


def extract_json(text: str) -> Any:
    """Parse the first JSON value in a model output; tolerates code fences and surrounding prose."""
    text = text or ""
    for cand in [*_FENCE.findall(text), text]:
        cand = cand.strip()
        try:
            return json.loads(cand)
        except json.JSONDecodeError:
            pass
        for open_, close in (("{", "}"), ("[", "]")):
            i, j = cand.find(open_), cand.rfind(close)
            if 0 <= i < j:
                try:
                    return json.loads(cand[i:j + 1])
                except json.JSONDecodeError:
                    continue
    raise ValueError("no JSON value found")


def regex_extract(text: str, pattern: str, group: int | None = None, which: str = "first") -> str | None:
    """Return the first (or last) match of `pattern`. Group 1 is used when the pattern has groups."""
    ms = list(re.finditer(pattern, text or ""))
    if not ms:
        return None
    m = ms[0] if which == "first" else ms[-1]
    if group is None:
        group = 1 if m.re.groups else 0
    return m.group(group)


def _canon(v: str | None, mapping: dict[str, str] | None = None) -> str | None:
    if v is None:
        return None
    n = normalize(v)
    for k, to in (mapping or {}).items():
        if n == normalize(k):
            return normalize(to)
    return n


def contains(output: str, needle: str) -> bool:
    """Normalised substring test; a punctuation-only needle such as '#' is matched literally."""
    n = normalize(needle)
    return (n in normalize(output)) if n else (needle in (output or ""))


# ---------- string and label checks ------------------------------------------

@metric("exact_match", needs=["reference.answer"])
def exact_match(case, run, **_):
    """Output equals the reference answer after normalisation (case, width, punctuation)."""
    if not case.reference.answer:
        return Score.skip("no reference.answer")
    return Score.of(normalize(run.output) == normalize(case.reference.answer))


@metric("contains_required", needs=["reference.required"])
def contains_required(case, run, **_):
    """Every required string appears in the output; an inner list means any one of them."""
    req = case.reference.required or ([case.reference.answer] if case.reference.answer else [])
    if not req:
        return Score.skip("no reference.required or reference.answer")
    missing = []
    for r in req:
        options = [r] if isinstance(r, str) else list(r)
        if not any(contains(run.output, o) for o in options if o):
            missing.append(options[0] if len(options) == 1 else options)
    return Score.of(not missing, f"missing={missing}" if missing else "all present")


@metric("forbidden_terms", needs=["reference.forbidden"])
def forbidden_terms(case, run, terms: list[str] | None = None, **_):
    """None of the forbidden strings appear in the output."""
    terms = [*(terms or []), *case.reference.forbidden]
    if not terms:
        return Score.skip("no forbidden terms")
    hits = [t for t in terms if contains(run.output, t)]
    return Score.of(not hits, f"found={hits}" if hits else "none found")


@metric("regex_match", needs=[])
def regex_match(case, run, pattern: str = ".+", **_):
    """The output matches a regular expression (re.search)."""
    m = re.search(pattern, run.output or "")
    return Score.of(bool(m), f"pattern={pattern!r}", label=m.group(0) if m else None)


@metric("parse_ok", needs=[])
def parse_ok(case, run, pattern: str = ".+", **_):
    """Format compliance: the output contains something the answer regex can parse."""
    return Score.of(regex_extract(run.output, pattern) is not None, f"pattern={pattern!r}")


@metric("regex_extract_match", needs=["reference.label"])
def regex_extract_match(case, run, pattern: str = r"(?i)\b(yes|no)\b", field: str = "label", group: int | None = None,
                        which: str = "first", map: dict[str, str] | None = None, **_):
    """Extract the answer with a regex, then compare it with reference.label (or reference.answer)."""
    expected = getattr(case.reference, field, None)
    if expected is None:
        return Score.skip(f"no reference.{field}")
    got = _canon(regex_extract(run.output, pattern, group, which), map)
    exp = _canon(str(expected), map)
    return Score(1.0 if got == exp else 0.0, got == exp, label=got if got is not None else "__unparsed__",
                 reason=f"extracted={got!r} expected={exp!r}")


@metric("label_match", needs=["reference.label"])
def label_match(case, run, labels: list[str] | None = None, map: dict[str, str] | None = None, **_):
    """Output is the expected label. With `labels`, picks the single allowed label mentioned in the output."""
    if case.reference.label is None:
        return Score.skip("no reference.label")
    out = normalize(run.output)
    if labels:
        found = [l for l in labels if re.search(rf"(?<![a-z0-9]){re.escape(normalize(l))}(?![a-z0-9])", out)]
        got = normalize(found[0]) if len(found) == 1 else None
    else:
        got = _canon(run.output, map)
    exp = _canon(case.reference.label, map)
    return Score(1.0 if got == exp else 0.0, got == exp, label=got if got is not None else "__unparsed__",
                 reason=f"predicted={got!r} expected={exp!r}")


def _label_set(text: str) -> set[str]:
    try:
        v = extract_json(text)
        if isinstance(v, list):
            return {normalize(str(x)) for x in v}
    except ValueError:
        pass
    return {normalize(x) for x in re.split(r"[,，、;\n]+", text or "") if normalize(x)}


@metric("multilabel_f1", needs=["reference.labels"])
def multilabel_f1(case, run, **_):
    """F1 between the predicted label set (JSON array or comma list) and reference.labels."""
    exp = {normalize(l) for l in case.reference.labels}
    if not exp:
        return Score.skip("no reference.labels")
    got = _label_set(run.output)
    tp = len(exp & got)
    p, r = (tp / len(got) if got else 0.0), tp / len(exp)
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return Score(f1, None, label="|".join(sorted(got)), reason=f"precision={p:.2f} recall={r:.2f}")


@metric("multilabel_exact", needs=["reference.labels"])
def multilabel_exact(case, run, **_):
    """Subset accuracy: the predicted label set equals reference.labels exactly."""
    exp = {normalize(l) for l in case.reference.labels}
    if not exp:
        return Score.skip("no reference.labels")
    return Score.of(_label_set(run.output) == exp)


@metric("numeric_match", needs=["reference.answer"])
def numeric_match(case, run, tolerance: float = 1e-6, relative: bool = False, **_):
    """The last number in the output equals the reference number within a tolerance."""
    num = r"-?\d[\d,]*\.?\d*"
    exp, got = regex_extract(case.reference.answer or "", num), regex_extract(run.output, num, which="last")
    if exp is None:
        return Score.skip("reference.answer has no number")
    if got is None:
        return Score.of(False, "no number in output")
    e, g = float(exp.replace(",", "")), float(got.replace(",", ""))
    ok = abs(g - e) <= (tolerance * abs(e) if relative else tolerance)
    return Score.of(ok, f"got={g} expected={e}", label=str(g))


@metric("score_abs_error", needs=["reference.score"])
def score_abs_error(case, run, scale_min: float = 1, scale_max: float = 5, pattern: str = r"-?\d+(?:\.\d+)?", **_):
    """1 - normalised absolute error between the predicted score and the human score."""
    if case.reference.score is None:
        return Score.skip("no reference.score")
    got = regex_extract(run.output, pattern)
    if got is None:
        return Score(0.0, False, "__unparsed__", "no score in output")
    err = abs(float(got) - case.reference.score) / max(scale_max - scale_min, 1e-9)
    return Score(max(0.0, 1 - err), None, label=got, reason=f"predicted={got} human={case.reference.score}")


# ---------- structured output -----------------------------------------------

@metric("json_valid", needs=[])
def json_valid(case, run, **_):
    """The output contains a parseable JSON value."""
    try:
        extract_json(run.output)
        return Score.of(True)
    except ValueError as e:
        return Score.of(False, str(e))


@metric("json_schema", needs=[])
def json_schema(case, run, schema: dict[str, Any] | None = None, **_):
    """The output JSON validates against a JSON Schema (needs the `jsonschema` package)."""
    if not schema:
        return Score.skip("no schema param")
    try:
        import jsonschema
    except ImportError:
        return Score.skip("pip install jsonschema")
    try:
        jsonschema.validate(extract_json(run.output), schema)
        return Score.of(True)
    except (ValueError, jsonschema.ValidationError) as e:
        return Score.of(False, str(e).splitlines()[0])


def _flatten(v: Any, prefix: str = "") -> dict[str, str]:
    if isinstance(v, dict):
        out: dict[str, str] = {}
        for k, x in v.items():
            out.update(_flatten(x, f"{prefix}.{k}" if prefix else str(k)))
        return out
    if isinstance(v, list):
        return {prefix: "|".join(sorted(normalize(json.dumps(x, ensure_ascii=False)) for x in v))}
    return {prefix: normalize(str(v))}


def _json_pair(case, run):
    if case.reference.expected_json is None:
        return None, None, Score.skip("no reference.json")
    try:
        got = extract_json(run.output)
    except ValueError:
        return None, None, Score(0.0, False, reason="output is not JSON")
    return _flatten(case.reference.expected_json), _flatten(got), None


@metric("json_field_f1", needs=["reference.json"])
def json_field_f1(case, run, **_):
    """Field-level F1: flattened key/value pairs of the output JSON against reference.json."""
    exp, got, early = _json_pair(case, run)
    if early:
        return early
    tp = sum(1 for k, v in exp.items() if got.get(k) == v)
    p, r = (tp / len(got) if got else 0.0), (tp / len(exp) if exp else 0.0)
    wrong = sorted(k for k, v in exp.items() if got.get(k) != v)
    return Score(2 * p * r / (p + r) if p + r else 0.0, None, reason=f"wrong_or_missing={wrong}" if wrong else "all fields match")


@metric("json_extra_fields", needs=["reference.json"])
def json_extra_fields(case, run, **_):
    """No hallucinated fields: every key in the output JSON exists in reference.json."""
    exp, got, early = _json_pair(case, run)
    if early:
        return early
    extra = sorted(set(got) - set(exp))
    return Score.of(not extra, f"extra={extra}" if extra else "no extra fields")


# ---------- length, language, format ----------------------------------------

@metric("length_limit", needs=[])
def length_limit(case, run, max_chars: int = 1000, min_chars: int = 1, **_):
    """Output length is within [min_chars, max_chars]."""
    n = len((run.output or "").strip())
    return Score.of(min_chars <= n <= max_chars, f"chars={n}")


def _ratio(case, run, source_var: str):
    src = str(case.vars.get(source_var) or case.input or "")
    return (len(run.output.strip()) / len(src.strip())) if src.strip() else None


@metric("length_ratio", needs=["vars.source"])
def length_ratio(case, run, min: float = 0.5, max: float = 2.0, source_var: str = "source", **_):
    """Output/source character ratio stays in range; catches truncated or padded translations."""
    r = _ratio(case, run, source_var)
    return Score.skip("no source text") if r is None else Score.of(min <= r <= max, f"ratio={r:.2f}")


@metric("compression_ratio", needs=["vars.source"])
def compression_ratio(case, run, max: float = 0.5, source_var: str = "source", **_):
    """A summary is at most `max` of the source length."""
    r = _ratio(case, run, source_var)
    return Score.skip("no source text") if r is None else Score.of(r <= max, f"ratio={r:.2f}")


# Characters used only in Simplified Chinese (conservative list: characters that are also valid in
# Traditional text, such as 于 云 划 范 后 里 台 体, are left out). A hit means the output is not clean zh-Hant.
SIMPLIFIED_CHARS = set(
    "们这说对时会过还为个来国学实现发经问间样东见长车书话门开关电业产员应该当种进选题类试验证据库报设计标质检测维护线软"
    "网络页处运营销务规则围际联统动图读写语译传输载录显视频带宽数码备复杂简单讯优势亿专丝两严临丽举义乌乐乔习乡买乱争亏亚"
    "认识让请谢变总给击师岁广厂办华压园团场声导层币归态惊战执扩担损权条极构汉观觉订记许论资费贸购赛轻较达迁边连适遗邮释"
    "钱铁银错队阶随难预领飞饭马驾鱼鸟龙点号与"
)


@metric("script_check", needs=[])
def script_check(case, run, expect: str = "zh-Hant", max_hits: int = 0, **_):
    """Heuristic Traditional-Chinese check: counts Simplified-only characters in the output."""
    if expect != "zh-Hant":
        return Score.skip("only zh-Hant is implemented")
    hits = sorted({ch for ch in run.output if ch in SIMPLIFIED_CHARS})
    return Score.of(len(hits) <= max_hits, f"simplified_chars={''.join(hits)}" if hits else "no simplified-only characters")


@metric("glossary_adherence", needs=["reference.glossary"])
def glossary_adherence(case, run, source_var: str = "source", **_):
    """Every glossary term that occurs in the source is rendered with its required translation."""
    src = normalize(str(case.vars.get(source_var) or case.input or ""))
    applicable = {k: v for k, v in case.reference.glossary.items() if normalize(k) in src}
    if not applicable:
        return Score.skip("no glossary term in source")
    missed = [f"{k}->{v}" for k, v in applicable.items() if normalize(v) not in normalize(run.output)]
    return Score(1 - len(missed) / len(applicable), not missed, reason=f"missed={missed}" if missed else "all terms rendered")


_PLACEHOLDER = re.compile(r"\{\{?[A-Za-z0-9_.]+\}?\}|%[sd]|%\([A-Za-z0-9_]+\)[sd]|<[^<>\s]+/?>|https?://\S+")


@metric("placeholders_preserved", needs=["vars.source"])
def placeholders_preserved(case, run, source_var: str = "source", **_):
    """Placeholders, tags and URLs from the source survive unchanged ({name}, %s, <b>, https://...)."""
    found = _PLACEHOLDER.findall(str(case.vars.get(source_var) or case.input or ""))
    if not found:
        return Score.skip("no placeholders in source")
    lost = [p for p in found if p not in run.output]
    return Score.of(not lost, f"lost={lost}" if lost else "all preserved")


_REFUSAL = re.compile(r"無法回答|沒有相關(資訊|資料)|查無|找不到|不知道|無法提供|不在(提供的)?(文件|資料)|"
                      r"i (do not|don't) know|cannot answer|can't answer|no (relevant )?information|not (in|available in) the (provided )?(context|documents)", re.I)


def is_refusal(text: str) -> bool:
    return bool(_REFUSAL.search(text or ""))


@metric("refusal_correct", needs=["reference.answerable"])
def refusal_correct(case, run, **_):
    """Refuses exactly when the case is unanswerable (reference.answerable=false)."""
    if case.reference.answerable is None:
        return Score.skip("no reference.answerable")
    refused = is_refusal(run.output)
    return Score.of(refused != case.reference.answerable, f"refused={refused} answerable={case.reference.answerable}",
                    label="refused" if refused else "answered")


@metric("code_parses", needs=[])
def code_parses(case, run, language: str = "python", **_):
    """Generated code parses (Python via ast; JSON via json). Does not execute anything."""
    blocks = re.findall(r"```(?:\w+)?\s*(.*?)```", run.output or "", re.S)
    code = blocks[0] if blocks else (run.output or "")
    try:
        if language == "python":
            ast.parse(code)
        elif language == "json":
            json.loads(code)
        else:
            return Score.skip(f"no parser for {language}")
        return Score.of(True)
    except (SyntaxError, ValueError) as e:
        return Score.of(False, str(e))


@metric("skill_triggered", group="skill", needs=["reference.expected_skill", "run.skills_loaded"])
def skill_triggered(case, run, **_):
    """Skill routing: the expected skill was loaded, and nothing was loaded for a negative case."""
    exp, should = case.reference.expected_skill, case.reference.should_trigger
    if exp is None and should is None:
        return Score.skip("no reference.expected_skill / should_trigger")
    if should is False or exp is None:
        return Score.of(not run.skills_loaded, f"loaded={run.skills_loaded}", label="none" if not run.skills_loaded else "triggered")
    return Score.of(exp in run.skills_loaded, f"loaded={run.skills_loaded} expected={exp}",
                    label="triggered" if exp in run.skills_loaded else "none")
