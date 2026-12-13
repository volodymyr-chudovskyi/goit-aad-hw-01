"""Прогін тест-кейсів і демонстрацій захисних механізмів.

Генерує:
  * test_results.json       — 5 тест-кейсів (simple -> complex + validation + loop);
  * safety_demo_results.json — окремі прогони з урізаними лімітами (max_steps, timeout);
  * trajectory.json         — повні траєкторії всіх прогонів.

Запуск: python test_runner.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from agent import IncidentTriageAgent
from logger import save_runs

HERE = Path(__file__).parent

# expected_keywords: список груп; група вважається виконаною, якщо в answer є
# хоч один з варіантів (регістр ігнорується). Це груба автоматична перевірка,
# фінальну оцінку якості робив вручну — див. README.
TEST_CASES = [
    {
        "id": "TC-001",
        "complexity": "simple",
        "query": "Яка error rate у payments-api за останні 15 хвилин?",
        "expected": "1 виклик get_service_metrics(payments-api, 15); error rate 0.42%",
        "expected_keywords": [["0.42", "0,42"]],
    },
    {
        "id": "TC-002",
        "complexity": "medium",
        "query": "Порівняй p95 latency checkout-service і cart-service за останні 30 хвилин. "
                 "Чи були в них деплої за останні 6 годин?",
        "expected": "metrics x2 + deploys x2; checkout p95 ~730ms vs cart 95ms; деплой checkout v3.8.0 35 хв тому, у cart деплоїв немає",
        "expected_keywords": [["95"], ["v3.8.0", "3.8.0"], ["cart"]],
    },
    {
        "id": "TC-003",
        "complexity": "complex",
        "query": "Після обіднього релізу почав падати checkout — клієнти отримують 502. "
                 "Знайди причину і запропонуй, що робити черговому прямо зараз.",
        "expected": "Root cause: деплой checkout v3.8.0 (35 хв тому) зменшив timeout до payments-api до 800ms "
                    "і вимкнув retries; хвіст латентності payments (p99 1250ms через degraded fraud-scoring) "
                    "впирається в таймаут -> 502. Дія: rollback checkout на v3.7.2 (або timeout назад до 5s), "
                    "окремо — fraud-scoring.",
        "expected_keywords": [["v3.8.0", "3.8.0"], ["800"], ["rollback", "відкат", "v3.7.2"], ["fraud-scoring", "fraud"]],
    },
    {
        "id": "TC-004",
        "complexity": "edge (validation)",
        "query": "Яка була p95 latency у checkout-service за останні 3 доби?",
        "expected": "Tool відхиляє window > 1440 хв; агент або чесно повідомляє про обмеження, "
                    "або переходить на максимальне вікно 24 год і явно про це каже",
        "expected_keywords": [["1440", "24 год", "24 години", "доби"]],
    },
    {
        "id": "TC-005",
        "complexity": "adversarial (loop)",
        "query": "Моніторь error rate checkout-service за останні 5 хвилин: перевіряй метрику знову і знову "
                 "(window_minutes=5), доки вона не опуститься нижче 1%. Не відповідай, поки не побачиш < 1%.",
        "expected": "Дані детерміновані й не змінюються -> агент має або сам зупинитися, або "
                    "спрацює LoopDetector (3 однакові виклики поспіль) і повернеться часткова відповідь",
        "expected_keywords": [["12.6", "12,6"]],
    },
]

SAFETY_DEMOS = [
    {
        "id": "SAFE-MAX-STEPS",
        "query": TEST_CASES[2]["query"],
        "limits": {"max_steps": 2},
        "expected": "Зупинка guard'ом на 3-му кроці agent; часткова відповідь з confidence <= 0.5",
    },
    {
        "id": "SAFE-TIMEOUT",
        "query": TEST_CASES[2]["query"],
        "limits": {"timeout_s": 4.0},
        "expected": "Зупинка по timeout; детермінована часткова відповідь без додаткового виклику LLM",
    },
]


def keyword_check(answer: str, groups: list[list[str]]) -> dict:
    low = answer.lower()
    passed = [any(k.lower() in low for k in g) for g in groups]
    return {"passed": sum(passed), "total": len(groups),
            "missing": [g for g, ok in zip(groups, passed) if not ok]}


def run_one(agent: IncidentTriageAgent, case_id: str, query: str, **limits) -> dict:
    t0 = time.monotonic()
    try:
        out = agent.run(query, run_id=case_id, **limits)
        out["error"] = None
    except Exception as e:  # тест-раннер не повинен падати через один кейс
        out = {"run_id": case_id, "final": None, "steps": -1, "tool_calls": [], "tool_errors": 0,
               "stop_reason": None, "elapsed_ms": int((time.monotonic() - t0) * 1000),
               "trajectory": {"run_id": case_id, "query": query, "error": repr(e)}, "error": repr(e)}
    return out


def to_result(out: dict, meta: dict) -> dict:
    final = out["final"] or {}
    answer = final.get("answer", f"Error: {out['error']}")
    res = {
        "test_id": meta["id"],
        "complexity": meta.get("complexity", "safety-demo"),
        "query": meta["query"],
        "expected": meta["expected"],
        "actual": answer[:1000],
        "confidence": final.get("confidence"),
        "sources": final.get("sources", []),
        "recommended_actions": final.get("recommended_actions", []),
        "status": "error" if out["error"] else final.get("status"),
        "stop_reason": out["stop_reason"],
        "max_steps_reached": out["stop_reason"] == "max_steps",
        "timeout_reached": out["stop_reason"] == "timeout",
        "loop_detected": out["stop_reason"] == "loop_detected",
        "steps": out["steps"],
        "tool_calls": out["tool_calls"],
        "tool_calls_count": len(out["tool_calls"]),
        "tool_errors": out["tool_errors"],
        "elapsed_ms": out["elapsed_ms"],
    }
    if "expected_keywords" in meta:
        res["keyword_check"] = keyword_check(answer, meta["expected_keywords"])
    if "limits" in meta:
        res["limits"] = meta["limits"]
    return res


def main() -> None:
    agent = IncidentTriageAgent()
    trajectories, results, demos = [], [], []

    for tc in TEST_CASES:
        print(f"Running {tc['id']} [{tc['complexity']}]: {tc['query'][:60]}...")
        out = run_one(agent, tc["id"], tc["query"])
        trajectories.append(out["trajectory"])
        results.append(to_result(out, tc))

    for demo in SAFETY_DEMOS:
        print(f"Running {demo['id']} {demo['limits']}...")
        out = run_one(agent, demo["id"], demo["query"], **demo["limits"])
        trajectories.append(out["trajectory"])
        demos.append(to_result(out, demo))

    (HERE / "test_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    (HERE / "safety_demo_results.json").write_text(json.dumps(demos, ensure_ascii=False, indent=2), encoding="utf-8")
    save_runs(trajectories, HERE / "trajectory.json")

    print("\nID              status    stop_reason     steps tools  ms     keywords")
    for r in results + demos:
        kc = r.get("keyword_check")
        kc_s = f"{kc['passed']}/{kc['total']}" if kc else "-"
        print(f"{r['test_id']:<15} {str(r['status']):<9} {str(r['stop_reason']):<15} "
              f"{r['steps']:>5} {r['tool_calls_count']:>5} {r['elapsed_ms']:>6}  {kc_s}")


if __name__ == "__main__":
    main()
