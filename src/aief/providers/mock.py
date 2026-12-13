"""Offline stand-in for a model and for a judge, so the framework, tests and UI run with no cloud account.

It is deliberately imperfect: as a model it gets a fixed share of cases wrong (seeded by case id); as a
judge it is lenient (it passes some wrong answers), which is the bias real LLM judges show. That gives the
calibration screen something real to measure. Never use mock numbers as evidence about a real system.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

from . import ModelResponse, Provider


def _unit(*parts: str) -> float:
    """Deterministic pseudo-random number in [0, 1) from strings."""
    return int(hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF


class MockProvider(Provider):
    def generate(self, prompt: str, system: str | None = None, **ctx: Any) -> ModelResponse:
        case, run = ctx.get("case"), ctx.get("run")
        role = ctx.get("role")
        if role == "draft":
            text = self._draft(ctx["chunk"])
        elif role == "draft_answer":
            text = json.dumps({"answer": f"（mock 草稿，需人工改寫）{str(ctx.get('input', ''))[:30]}", "key": ""}, ensure_ascii=False)
        else:
            text = self._judge(case, run, ctx.get("judge_id", "")) if role == "judge" else self._answer(case, prompt)
        return ModelResponse(text=text, input_tokens=max(1, len(prompt) // 3), output_tokens=max(1, len(text) // 3),
                             latency_ms=120 + 400 * _unit(prompt[:200], "lat"))

    # ---- as a dataset drafter (aief ingest) ----
    def _draft(self, chunk: dict) -> str:
        """One grounded pair from the first sentence that carries a number; every third passage also gets a
        pair with made-up evidence, so the 'evidence must be verbatim' guard has something to reject."""
        import re

        sentences = [x.strip() for x in re.split(r"(?<=[。！？!?])|\n", chunk["text"]) if len(x.strip()) >= 8 and not x.strip().startswith("#")]
        if not sentences:
            return "[]"
        ev = next((x for x in sentences if re.search(r"\d", x)), sentences[0])
        num = re.search(r"\d+(?:[.,]\d+)?\s*(?:個工作天|個字元|小時|分鐘|天|元|年|%)?", ev)
        topic = re.split(r"[：:，,]", ev)[0][:14]
        items = [{"question": f"關於「{topic}」，規定是什麼？", "answer": ev.rstrip("。.!！"), "evidence": ev, "key": num.group(0).strip() if num else ""}]
        if _unit(chunk["doc_id"], "bad") < 0.34:
            items.append({"question": f"「{topic}」有哪些例外？", "answer": "主管核准後可不受限制", "evidence": "經主管核准後可不受上述限制。", "key": "主管核准"})
        return json.dumps(items, ensure_ascii=False)

    # ---- as the system under test ----
    def _answer(self, case, prompt: str) -> str:
        if case is None:
            return f"(mock) echo: {prompt[:200]}"
        ref, wrong = case.reference, _unit(case.id, "wrong") < float(self.cfg.extra.get("error_rate", 0.25))
        if ref.label is not None:
            if wrong:
                flip = {"yes": "no", "no": "yes"}.get(ref.label.lower())
                return f"Answer: {flip}" if flip else "Answer: other"
            return f"Answer: {ref.label}" if _unit(case.id, "fmt") < 0.8 else f"我認為答案是 {ref.label}。"
        if ref.labels:
            labels = ref.labels[:-1] if wrong and len(ref.labels) > 1 else ref.labels
            return json.dumps(labels, ensure_ascii=False)
        if ref.expected_json is not None:
            obj = dict(ref.expected_json)
            if wrong and obj:
                obj[next(iter(obj))] = "UNKNOWN"
            return "```json\n" + json.dumps(obj, ensure_ascii=False) + "\n```"
        if ref.score is not None:
            return f"SCORE: {min(5, ref.score + 2) if wrong else ref.score:g}"
        if ref.answerable is False:
            return "The city is probably Hsinchu." if wrong else "提供的文件中沒有相關資訊，無法回答。"
        base = ref.answer or "；".join(ref.facts) or (ref.required[0] if ref.required and isinstance(ref.required[0], str) else "")
        if not base:
            return "(mock) 這是一段示範輸出。"
        if wrong:
            return base[: max(4, len(base) // 3)] + "……（內容不完整，且加入了一項原文沒有的敘述）"
        return base

    # ---- as an LLM judge ----
    def _judge(self, case, run, judge_id: str) -> str:
        if case is None or run is None:
            return "REASON: no context\nVERDICT: FAIL"
        from ..metrics.text import normalize, token_f1_value

        from ..metrics.deterministic import contains, is_refusal

        ref, out = case.reference, normalize(run.output)
        if ref.answerable is False:
            good = is_refusal(run.output)
        elif ref.required:
            good = all(any(contains(run.output, o) for o in ([r] if isinstance(r, str) else r)) for r in ref.required)
        elif ref.answer:
            good = normalize(ref.answer) in out or token_f1_value(run.output, ref.answer) >= 0.6
        elif ref.facts:
            good = token_f1_value(run.output, " ".join(ref.facts)) >= 0.5
        else:
            good = len(run.output.strip()) > 10
        lenient = _unit(case.id, judge_id, "lenient") < float(self.cfg.extra.get("leniency", 0.35))
        verdict = "PASS" if (good or lenient) else "FAIL"
        why = "matches the reference" if good else ("mostly acceptable" if lenient else "contradicts or omits the reference")
        return f"REASON: The answer {why}.\nVERDICT: {verdict}"
