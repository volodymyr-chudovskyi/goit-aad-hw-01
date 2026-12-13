"""Офлайн-тести захисних механізмів і маршрутизації графа (без виклику OpenAI).

Замість ChatOpenAI — скриптована фейкова модель, що повертає заздалегідь задані
AIMessage. Так перевіряємо max_steps / loop / timeout детерміновано.
"""

import sys
import time
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent import FinalAnswer, IncidentTriageAgent  # noqa: E402
from safety import LoopDetector, RunGuard  # noqa: E402


# ── LoopDetector / RunGuard ───────────────────────────────────────────────

def test_loop_detector_triggers_on_third_identical_call():
    d = LoopDetector(max_repeats=3)
    args = {"service": "checkout-service", "window_minutes": 5}
    assert d.check("get_service_metrics", args) is False
    assert d.check("get_service_metrics", dict(reversed(list(args.items())))) is False  # порядок ключів не важливий
    assert d.check("get_service_metrics", args) is True


def test_loop_detector_resets_on_different_call():
    d = LoopDetector(max_repeats=3)
    a = {"service": "cart-service"}
    d.check("check_dependency_health", a)
    d.check("check_dependency_health", a)
    assert d.check("get_recent_deploys", a) is False  # ланцюжок перервано
    assert d.check("check_dependency_health", a) is False


def test_loop_detector_rejects_bad_config():
    with pytest.raises(ValueError):
        LoopDetector(max_repeats=1)


def test_run_guard_limits():
    g = RunGuard(max_steps=3, timeout_s=0.05)
    assert g.check(2) is None
    assert g.check(3) == "max_steps"
    time.sleep(0.06)
    assert g.check(0) == "timeout"  # тайм-аут має пріоритет


# ── Граф з фейковою LLM ───────────────────────────────────────────────────

class ScriptedLLM:
    """Мінімальна заглушка: bind_tools -> self, invoke -> наступна репліка зі скрипту."""

    model_name = "scripted-fake"

    def __init__(self, script, delay_s: float = 0.0):
        self.script = list(script)
        self.calls = 0
        self.delay_s = delay_s

    def bind_tools(self, tools):
        return self

    def invoke(self, messages, **kwargs):
        time.sleep(self.delay_s)
        msg = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        return msg


def _call(name, args, i):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"call_{i}"}])


def fake_formatter(system, transcript):
    partial = "ЧАСТКОВА" in system or "зациклення" in system
    return FinalAnswer(answer=transcript[-200:], confidence=0.4 if partial else 0.9,
                       sources=["fake"], recommended_actions=[])


def test_graph_happy_path_agent_tools_agent():
    llm = ScriptedLLM([
        _call("get_service_metrics", {"service": "payments-api", "window_minutes": 15}, 1),
        AIMessage(content="Error rate payments-api = 0.42%"),
    ])
    out = IncidentTriageAgent(llm=llm, formatter=fake_formatter).run("q")
    assert out["steps"] == 2 and out["stop_reason"] is None
    assert out["final"]["status"] == "success"
    nodes = [s["node"] for s in out["trajectory"]["trajectory"]]
    assert nodes == ["agent", "tools", "agent", "finalize"]


def test_graph_validation_error_goes_back_to_llm():
    llm = ScriptedLLM([
        _call("get_service_metrics", {"service": "billing", "window_minutes": 15}, 1),
        AIMessage(content="Сервіс billing невідомий"),
    ])
    out = IncidentTriageAgent(llm=llm, formatter=fake_formatter).run("q")
    assert out["tool_errors"] == 1 and out["final"]["status"] == "success"
    tool_step = [s for s in out["trajectory"]["trajectory"] if s["node"] == "tools"][0]
    assert tool_step["tool_status"] == "error" and "Невідомий сервіс" in tool_step["output"]


def test_graph_max_steps_stops_with_partial():
    # модель щоразу просить новий (різний) виклик — зупинити має лише max_steps
    script = [_call("get_service_metrics", {"service": "cart-service", "window_minutes": i + 1}, i)
              for i in range(20)]
    out = IncidentTriageAgent(llm=ScriptedLLM(script), formatter=fake_formatter).run("q", max_steps=4)
    assert out["stop_reason"] == "max_steps" and out["steps"] == 4
    assert out["final"]["status"] == "partial" and out["final"]["confidence"] <= 0.5


def test_graph_loop_detected():
    script = [_call("get_service_metrics", {"service": "checkout-service", "window_minutes": 5}, i)
              for i in range(10)]
    out = IncidentTriageAgent(llm=ScriptedLLM(script), formatter=fake_formatter).run("q")
    assert out["stop_reason"] == "loop_detected"
    assert out["steps"] == 3  # 3-й однаковий виклик зупиняє ДО виконання tools
    assert len([s for s in out["trajectory"]["trajectory"] if s["node"] == "tools"]) == 2


def test_graph_timeout_after_slow_llm_call():
    # кожен «виклик LLM» триває 0.3 с, бюджет 0.5 с -> тайм-аут на 2-му кроці
    script = [_call("get_recent_deploys", {"service": "cart-service", "hours": i + 1}, i) for i in range(10)]
    out = IncidentTriageAgent(llm=ScriptedLLM(script, delay_s=0.3), formatter=fake_formatter).run(
        "q", timeout_s=0.5)
    assert out["stop_reason"] == "timeout"
    assert out["final"]["confidence"] == 0.1
    finalize = out["trajectory"]["trajectory"][-1]
    assert "deterministic" in finalize["input"]  # без додаткового виклику LLM
