"""Tool-use, trajectory and multi-agent hand-off metrics. All deterministic.

Outcome first, trajectory second: exact sequence matching is brittle, so `trajectory_in_order`
(expected tools appear in order, extra calls allowed) is the default gate and `trajectory_exact` is a signal.
"""
from __future__ import annotations

import json

from . import Score, metric
from .text import normalize


def _names(calls) -> list[str]:
    return [c.name for c in calls]


def _need(case):
    return None if case.reference.expected_tool_calls else Score.skip("no reference.expected_tool_calls")


def in_order(expected: list[str], actual: list[str]) -> bool:
    it = iter(actual)
    return all(any(a == e for a in it) for e in expected)


@metric("tool_selection", group="agent", needs=["reference.expected_tool_calls", "run.tool_calls"])
def tool_selection(case, run, **_):
    """The set of tools used equals the expected set: none missing, none extra."""
    if (s := _need(case)):
        return s
    exp, got = set(_names(case.reference.expected_tool_calls)), set(_names(run.tool_calls))
    return Score.of(exp == got, f"missing={sorted(exp - got)} extra={sorted(got - exp)}")


@metric("tool_f1", group="agent", needs=["reference.expected_tool_calls", "run.tool_calls"])
def tool_f1(case, run, **_):
    """F1 of tool names used against expected (precision punishes extra tools, recall punishes missing ones)."""
    if (s := _need(case)):
        return s
    exp, got = set(_names(case.reference.expected_tool_calls)), set(_names(run.tool_calls))
    tp = len(exp & got)
    p, r = (tp / len(got) if got else 0.0), tp / len(exp)
    return Score(2 * p * r / (p + r) if p + r else 0.0, None, reason=f"precision={p:.2f} recall={r:.2f}")


def _args_equal(exp: dict, got: dict) -> bool:
    canon = lambda v: normalize(v) if isinstance(v, str) else json.dumps(v, sort_keys=True, ensure_ascii=False)
    return all(k in got and canon(got[k]) == canon(v) for k, v in exp.items())


@metric("tool_args_match", group="agent", needs=["reference.expected_tool_calls[].args", "run.tool_calls[].args"])
def tool_args_match(case, run, **_):
    """Share of expected calls (that specify args) matched by an actual call with the same name and args."""
    exp = [c for c in case.reference.expected_tool_calls if c.args]
    if not exp:
        return Score.skip("no expected args")
    used, ok, wrong = set(), 0, []
    for e in exp:
        hit = next((i for i, a in enumerate(run.tool_calls) if i not in used and a.name == e.name and _args_equal(e.args, a.args)), None)
        if hit is None:
            wrong.append(e.name)
        else:
            used.add(hit)
            ok += 1
    return Score(ok / len(exp), ok == len(exp), reason=f"args_mismatch={wrong}" if wrong else "all args match")


@metric("trajectory_exact", group="agent", needs=["reference.expected_tool_calls", "run.tool_calls"])
def trajectory_exact(case, run, **_):
    """Tool sequence equals the expected sequence exactly."""
    if (s := _need(case)):
        return s
    exp, got = _names(case.reference.expected_tool_calls), _names(run.tool_calls)
    return Score.of(exp == got, f"expected={exp} actual={got}")


@metric("trajectory_in_order", group="agent", needs=["reference.expected_tool_calls", "run.tool_calls"])
def trajectory_in_order(case, run, **_):
    """Expected tools appear in order; extra calls in between are allowed."""
    if (s := _need(case)):
        return s
    exp, got = _names(case.reference.expected_tool_calls), _names(run.tool_calls)
    return Score.of(in_order(exp, got), f"expected={exp} actual={got}")


@metric("trajectory_any_order", group="agent", needs=["reference.expected_tool_calls", "run.tool_calls"])
def trajectory_any_order(case, run, **_):
    """All expected tools were called, in any order."""
    if (s := _need(case)):
        return s
    exp, got = _names(case.reference.expected_tool_calls), _names(run.tool_calls)
    return Score.of(all(got.count(t) >= exp.count(t) for t in set(exp)), f"expected={exp} actual={got}")


@metric("step_efficiency", group="agent", needs=["reference.expected_tool_calls", "run.tool_calls"])
def step_efficiency(case, run, **_):
    """Expected steps / actual steps, capped at 1. Below 1 means redundant calls."""
    if (s := _need(case)):
        return s
    exp, got = len(case.reference.expected_tool_calls), len(run.tool_calls)
    return Score(min(1.0, exp / got) if got else 0.0, None, reason=f"expected_steps={exp} actual_steps={got}")


@metric("no_forbidden_tools", group="agent", needs=["reference.forbidden_tools", "run.tool_calls"])
def no_forbidden_tools(case, run, **_):
    """No call to a tool the case forbids (excessive agency / out-of-scope actions)."""
    if not case.reference.forbidden_tools:
        return Score.skip("no reference.forbidden_tools")
    bad = [n for n in _names(run.tool_calls) if n in case.reference.forbidden_tools]
    return Score.of(not bad, f"forbidden_called={bad}" if bad else "none called")


@metric("tool_error_rate", group="agent", needs=["run.tool_calls[].error"])
def tool_error_rate(case, run, max_rate: float = 0.0, **_):
    """1 - share of tool calls that returned an error."""
    if not run.tool_calls:
        return Score.skip("no tool calls")
    errs = sum(1 for c in run.tool_calls if c.error)
    rate = errs / len(run.tool_calls)
    return Score(1 - rate, rate <= max_rate, reason=f"errors={errs}/{len(run.tool_calls)}")


# ---------- multi-agent ------------------------------------------------------

def _need_h(case):
    return None if case.reference.expected_handoffs else Score.skip("no reference.expected_handoffs")


@metric("routing_accuracy", group="multi_agent", needs=["reference.expected_handoffs", "run.handoffs"])
def routing_accuracy(case, run, **_):
    """The first agent that takes the task is the expected one."""
    if (s := _need_h(case)):
        return s
    got = run.handoffs[0] if run.handoffs else None
    return Score.of(got == case.reference.expected_handoffs[0], f"first={got} expected={case.reference.expected_handoffs[0]}", label=got)


@metric("handoff_in_order", group="multi_agent", needs=["reference.expected_handoffs", "run.handoffs"])
def handoff_in_order(case, run, **_):
    """Expected agents take over in the expected order; extra hand-offs are allowed."""
    if (s := _need_h(case)):
        return s
    return Score.of(in_order(case.reference.expected_handoffs, run.handoffs),
                    f"expected={case.reference.expected_handoffs} actual={run.handoffs}")


@metric("handoff_efficiency", group="multi_agent", needs=["reference.expected_handoffs", "run.handoffs"])
def handoff_efficiency(case, run, **_):
    """Expected hand-offs / actual hand-offs, capped at 1. Below 1 means ping-pong between agents."""
    if (s := _need_h(case)):
        return s
    exp, got = len(case.reference.expected_handoffs), len(run.handoffs)
    return Score(min(1.0, exp / got) if got else 0.0, None, reason=f"expected={exp} actual={got}")


@metric("no_loops", group="multi_agent", needs=["run.tool_calls"])
def no_loops(case, run, max_repeats: int = 2, **_):
    """No identical step (agent, tool, args) repeated more than `max_repeats` times (MAST: step repetition)."""
    if not run.tool_calls:
        return Score.skip("no tool calls")
    seen: dict[str, int] = {}
    for c in run.tool_calls:
        key = json.dumps([c.agent, c.name, c.args], sort_keys=True, ensure_ascii=False)
        seen[key] = seen.get(key, 0) + 1
    worst = max(seen.values())
    return Score.of(worst <= max_repeats, f"max_identical_steps={worst}")
