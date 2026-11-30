"""
Human-in-the-Loop (HITL) для Plan-and-Execute агента (Завдання 4).
Реалізує:
- Окремий детермінований вузол approval_gate з interrupt() перед ризиковим tool dispatch_rework_order,
- Маршрутизацію через LangGraph Command API,
- Три сценарії рішення людини: approve, edit (зміна параметрів), reject,
- Аудит рішень людини та persistence у спільному файлі agent_state.db (SqliteSaver).
"""

from __future__ import annotations

import json
import time
from typing import Any, Literal, Optional

from langchain_core.messages import AIMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from knowledge import search_knowledge
from plan_execute import (
    DB_PATH,
    MAX_REPLANS,
    Plan,
    PlanExecuteState,
    ReplanDecision,
    create_llm,
    create_sqlite_saver,
    extract_text,
    format_tools_catalog,
    invoke_with_retry,
)
from tools import ALL_DOMAIN_TOOLS, RISKY_TOOL_NAMES


# ── Розширений стан графа з підтримкою HITL ───────────────────────────────────

class HITLPlanExecuteState(PlanExecuteState):
    """Стан Plan-and-Execute графа з полями для pending-дії та журналу апрувів."""

    pending_action: Optional[dict[str, Any]]
    approval_log: list[dict[str, Any]]


def make_hitl_initial_state(query: str) -> HITLPlanExecuteState:
    """Формує початковий стан для HITL-графа."""
    return {
        "messages": [HumanMessage(content=query)],
        "goal": "",
        "plan": [],
        "current_step": 0,
        "results": [],
        "tool_history": [],
        "replan_count": 0,
        "completed": False,
        "final_answer": "",
        "pending_action": None,
        "approval_log": [],
    }


# ── Побудова Plan-and-Execute графа з HITL Approval Gate ──────────────────────

def build_hitl_graph(
    llm: Optional[ChatGoogleGenerativeAI] = None,
    checkpointer: Optional[Any] = None,
    verbose: bool = True,
):
    """Компілює Plan-and-Execute граф із вузлом approval_gate (interrupt/resume)."""
    if checkpointer is None:
        raise ValueError("Для роботи HITL (interrupt/resume) обов'язково потрібен checkpointer (SqliteSaver).")

    base_llm = llm or create_llm()
    active_tools = [*ALL_DOMAIN_TOOLS, search_knowledge]
    tools_by_name = {t.name: t for t in active_tools}
    tools_catalog = format_tools_catalog(active_tools)

    planner_llm = base_llm.with_structured_output(Plan)
    replanner_llm = base_llm.with_structured_output(ReplanDecision)
    executor_llm = base_llm.bind_tools(active_tools)

    # ── Вузол 1: Planner ──────────────────────────────────────────────────────
    def planner_node(state: HITLPlanExecuteState) -> dict:
        user_msgs = [extract_text(m.content) for m in state["messages"] if isinstance(m, HumanMessage)]
        user_query = user_msgs[-1] if user_msgs else ""

        prompt = (
            "Ти — архітектор MLOps / Computer Vision DataOps. Склади короткий покроковий план.\n\n"
            f"Доступні інструменти:\n{tools_catalog}\n\n"
            "Правила:\n"
            "1. Створюй 1–3 конкретні кроки без дублювання.\n"
            "2. Якщо користувач просить порахувати бюджет і відправити замовлення на перерозмітку — "
            "спочатку estimate_labeling_budget, потім окремим кроком dispatch_rework_order.\n"
            "3. Якщо всі параметри замовлення (включно з бюджетом) вже вказано у запиті — "
            "достатньо 1 кроку з викликом dispatch_rework_order.\n\n"
            f"Запит користувача: {user_query}"
        )

        plan: Plan = invoke_with_retry(lambda: planner_llm.invoke([HumanMessage(content=prompt)]))
        if verbose:
            print(f"  [planner] Ціль: {plan.goal}", flush=True)
            for idx, s in enumerate(plan.steps, start=1):
                print(f"    {idx}. {s}", flush=True)

        return {
            "goal": plan.goal,
            "plan": plan.steps,
            "current_step": 0,
            "results": [],
            "tool_history": [],
            "replan_count": 0,
            "completed": False,
            "final_answer": "",
            "pending_action": None,
            "approval_log": [],
            "messages": [AIMessage(content=f"Складено план ({len(plan.steps)} кроків): {plan.steps}")],
        }

    # ── Вузол 2: Executor (виконує безпечні tools або передає ризикові у gate) ─
    def executor_node(
        state: HITLPlanExecuteState,
    ) -> Command[Literal["approval_gate", "replanner"]]:
        step_idx = state.get("current_step", 0)
        plan = state.get("plan", [])

        if step_idx >= len(plan):
            return Command(update={"completed": True}, goto="replanner")

        step_text = plan[step_idx]
        prev_results = "\n".join(state.get("results", [])) or "(поки немає виконаних кроків)"
        user_msgs = [extract_text(m.content) for m in state["messages"] if isinstance(m, HumanMessage)]
        user_query = user_msgs[-1] if user_msgs else ""

        prompt = (
            "Ти — Executor MLOps/CV-агента. Виконай поточний крок плану, викликавши потрібний інструмент.\n"
            f"Оригінальний запит: {user_query}\n"
            f"Попередні результати:\n{prev_results}\n\n"
            f"Поточний крок ({step_idx + 1}/{len(plan)}): {step_text}\n\n"
            "Підставляй точні значення із запиту або попередніх результатів. "
            "Якщо це крок оформлення/відправки замовлення на перерозмітку — виклич dispatch_rework_order."
        )

        if verbose:
            print(f"  [executor] Крок {step_idx + 1}/{len(plan)}: {step_text}", flush=True)

        response: AIMessage = invoke_with_retry(
            lambda: executor_llm.invoke([HumanMessage(content=prompt)])
        )

        safe_outputs: list[str] = []
        safe_called: list[str] = []
        risky_call: Optional[dict[str, Any]] = None

        if response.tool_calls:
            for tc in response.tool_calls:
                t_name = str(tc.get("name", "unknown"))
                t_args = tc.get("args", {}) or {}

                # Ризиковий інструмент НЕ виконуємо напряму — відправляємо в approval_gate
                if t_name in RISKY_TOOL_NAMES:
                    risky_call = {
                        "tool_name": t_name,
                        "args": t_args,
                        "step_idx": step_idx,
                        "step_text": step_text,
                        "safe_prefix_outputs": list(safe_outputs),
                        "safe_prefix_tools": list(safe_called),
                    }
                    if verbose:
                        print(
                            f"    -> [HITL] Перехоплено ризиковий tool '{t_name}' -> передача в approval_gate",
                            flush=True,
                        )
                    break

                # Безпечний інструмент виконуємо одразу
                safe_called.append(t_name)
                tool_fn = tools_by_name.get(t_name)
                if tool_fn is None:
                    out = f"Помилка: невідомий інструмент '{t_name}'"
                else:
                    try:
                        out = str(tool_fn.invoke(t_args))
                    except Exception as exc:
                        out = f"Помилка виконання {t_name}: {exc}"

                safe_outputs.append(f"{t_name}({json.dumps(t_args, ensure_ascii=False)}) -> {out}")
                if verbose:
                    print(f"    -> tool {t_name}: {out[:160]}{'...' if len(out) > 160 else ''}", flush=True)

        if risky_call is not None:
            return Command(
                update={"pending_action": risky_call},
                goto="approval_gate",
            )

        if not safe_outputs:
            text_out = extract_text(response.content) or "(виконано без виклику інструментів)"
            safe_outputs.append(text_out)

        step_summary = f"Крок {step_idx + 1} [{step_text}]: " + " | ".join(safe_outputs)
        return Command(
            update={
                "current_step": step_idx + 1,
                "results": [*state.get("results", []), step_summary],
                "tool_history": [*state.get("tool_history", []), *safe_called],
                "messages": [AIMessage(content=step_summary)],
            },
            goto="replanner",
        )

    # ── Вузол 3: Approval Gate (детермінований HITL, без викликів LLM) ────────
    def approval_gate_node(state: HITLPlanExecuteState) -> Command[Literal["replanner"]]:
        pending = state.get("pending_action")
        if not pending:
            return Command(goto="replanner")

        tool_name = str(pending["tool_name"])
        original_args = dict(pending["args"])
        step_idx = int(pending["step_idx"])
        step_text = str(pending["step_text"])
        prefix_outputs = list(pending.get("safe_prefix_outputs", []))
        prefix_tools = list(pending.get("safe_prefix_tools", []))

        # Детермінований payload напряму з фактичних аргументів (захист від OWASP ASI09)
        interrupt_payload = {
            "gate": "approval_gate",
            "risk_level": "HIGH",
            "tool_name": tool_name,
            "args": original_args,
            "allowed_actions": ["approve", "edit", "reject"],
            "summary": (
                f"Запит підтвердження ризикової дії '{tool_name}': "
                f"партія={original_args.get('batch_id')}, "
                f"підрядник={original_args.get('vendor_name')}, "
                f"кадрів={original_args.get('images_count')}, "
                f"бюджет=${original_args.get('estimated_budget_usd')}, "
                f"prelabeling={original_args.get('prelabeling_assist')}, "
                f"пріоритет={original_args.get('priority')}"
            ),
        }

        # ЗУПИНКА ГРАФА: стан зберігається у SqliteSaver до Command(resume=...)
        decision = interrupt(interrupt_payload)

        # Нормалізація формату відповіді людини (підтримка 'action' і 'approved')
        if not isinstance(decision, dict):
            decision = {"action": "reject", "reason": "Некоректний формат рішення оператора"}

        action = str(decision.get("action", "")).lower().strip()
        if not action:
            action = "approve" if decision.get("approved") else "reject"

        reviewer = str(decision.get("reviewer", "dataops_manager"))
        called_tools = list(prefix_tools)
        outputs = list(prefix_outputs)
        audit_entry: dict[str, Any] = {
            "tool_name": tool_name,
            "action": action,
            "reviewer": reviewer,
            "original_args": original_args,
        }

        tool_fn = tools_by_name[tool_name]

        if action == "approve":
            try:
                tool_result = str(tool_fn.invoke(original_args))
                called_tools.append(tool_name)
                audit_entry["executed"] = True
            except Exception as exc:
                tool_result = f"Помилка виконання після approve: {exc}"
                audit_entry["executed"] = False
            outputs.append(
                f"{tool_name} [APPROVED by {reviewer}]({json.dumps(original_args, ensure_ascii=False)}) -> {tool_result}"
            )
            audit_entry["final_args"] = original_args
            if verbose:
                status_word = "виконано" if audit_entry["executed"] else "НЕ виконано"
                print(f"  [approval_gate] APPROVED ({reviewer}) -> {status_word} {tool_name}: {tool_result}", flush=True)

        elif action == "edit":
            overrides = decision.get("overrides", {})
            if not isinstance(overrides, dict):
                overrides = {}
            edited_args = {**original_args, **overrides}
            try:
                tool_result = str(tool_fn.invoke(edited_args))
                called_tools.append(tool_name)
                audit_entry["executed"] = True
            except Exception as exc:
                tool_result = f"Помилка валідації змінених параметрів: {exc}"
                audit_entry["executed"] = False
            outputs.append(
                f"{tool_name} [EDITED & APPROVED by {reviewer} | overrides={json.dumps(overrides, ensure_ascii=False)}]"
                f"({json.dumps(edited_args, ensure_ascii=False)}) -> {tool_result}"
            )
            audit_entry["overrides"] = overrides
            audit_entry["final_args"] = edited_args
            if verbose:
                status_word = "виконано" if audit_entry["executed"] else "НЕ виконано"
                print(
                    f"  [approval_gate] EDITED ({reviewer}, overrides={overrides}) -> "
                    f"{status_word} {tool_name}: {tool_result}",
                    flush=True,
                )

        else:
            # action == "reject" — ризиковий інструмент НЕ викликається
            reason = str(decision.get("reason", "Відхилено оператором без пояснення"))
            outputs.append(
                f"{tool_name} [REJECTED by {reviewer}]: дію скасовано, замовлення НЕ відправлено. Причина: {reason}"
            )
            audit_entry["executed"] = False
            audit_entry["reason"] = reason
            if verbose:
                print(f"  [approval_gate] REJECTED ({reviewer}) -> {tool_name} НЕ виконано. Причина: {reason}", flush=True)

        step_summary = f"Крок {step_idx + 1} [{step_text}]: " + " | ".join(outputs)
        return Command(
            update={
                "pending_action": None,
                "current_step": step_idx + 1,
                "results": [*state.get("results", []), step_summary],
                "tool_history": [*state.get("tool_history", []), *called_tools],
                "approval_log": [*state.get("approval_log", []), audit_entry],
                "messages": [AIMessage(content=step_summary)],
            },
            goto="replanner",
        )

    # ── Вузол 4: Replanner ────────────────────────────────────────────────────
    def replanner_node(state: HITLPlanExecuteState) -> Command[Literal["executor", "__end__"]]:
        plan = state.get("plan", [])
        step_idx = state.get("current_step", 0)
        results = state.get("results", [])
        replan_count = state.get("replan_count", 0)
        remaining = plan[step_idx:]

        user_msgs = [extract_text(m.content) for m in state["messages"] if isinstance(m, HumanMessage)]
        user_query = user_msgs[-1] if user_msgs else ""
        results_block = "\n".join(results) or "(немає)"

        # Якщо всі кроки завершено або людина відхилила ризикову дію — підсумовуємо результат
        human_rejected = any("[REJECTED" in r for r in results)
        if not remaining or human_rejected:
            synth_prompt = (
                "Сформуй стислий та точний підсумок виконання для менеджера DataOps українською мовою "
                "ВИКЛЮЧНО на основі фактичних результатів (GROUND TRUTH).\n"
                "Явно вкажи: статус HITL-підтвердження (схвалено / змінено / відхилено), "
                "order_id (якщо замовлення відправлено) або факт скасування, та всі точні цифри.\n\n"
                f"Запит користувача: {user_query}\n"
                f"Фактичні результати:\n{results_block}"
            )
            final_msg: AIMessage = invoke_with_retry(
                lambda: base_llm.invoke([HumanMessage(content=synth_prompt)])
            )
            final_text = extract_text(final_msg.content)
            if verbose:
                reason_tag = "відхилено оператором" if human_rejected else "усі кроки виконано"
                print(f"  [replanner] action=finish ({reason_tag})", flush=True)
            return Command(
                update={
                    "completed": True,
                    "final_answer": final_text,
                    "messages": [AIMessage(content=final_text)],
                },
                goto="__end__",
            )

        prompt = (
            "Ти — Replanner у HITL Plan-and-Execute агенті.\n"
            f"Запит: {user_query}\n"
            f"План: {plan}\n"
            f"Виконано кроків: {step_idx}/{len(plan)}\n"
            f"Результати:\n{results_block}\n"
            f"Залишилось: {remaining}\n"
            f"Перепланувань: {replan_count}/{MAX_REPLANS}\n\n"
            "Обери 'continue', якщо залишкові кроки потрібні, 'replan' при зміні умов, або 'finish' якщо все виконано."
        )

        decision: ReplanDecision = invoke_with_retry(
            lambda: replanner_llm.invoke([HumanMessage(content=prompt)])
        )
        if verbose:
            print(f"  [replanner] action={decision.action} | {decision.reasoning}", flush=True)

        if decision.action == "finish":
            answer = decision.final_answer or results_block
            return Command(
                update={
                    "completed": True,
                    "final_answer": answer,
                    "messages": [AIMessage(content=answer)],
                },
                goto="__end__",
            )

        if decision.action == "replan" and decision.updated_steps and replan_count < MAX_REPLANS:
            new_plan = [*plan[:step_idx], *decision.updated_steps]
            return Command(
                update={
                    "plan": new_plan,
                    "replan_count": replan_count + 1,
                    "messages": [AIMessage(content=f"Перепланування: {decision.updated_steps}")],
                },
                goto="executor",
            )

        return Command(goto="executor")

    # Збірка графа (Command API керує переходами після executor, approval_gate та replanner)
    graph = StateGraph(HITLPlanExecuteState)
    graph.add_node("planner", planner_node)
    graph.add_node("executor", executor_node)
    graph.add_node("approval_gate", approval_gate_node)
    graph.add_node("replanner", replanner_node)

    graph.add_edge(START, "planner")
    graph.add_edge("planner", "executor")

    return graph.compile(checkpointer=checkpointer)


def _extract_interrupt_payload(invoke_result: dict[str, Any], app: Any, config: dict) -> dict[str, Any]:
    """Дістає payload із __interrupt__ або get_state(config).tasks."""
    interrupts = invoke_result.get("__interrupt__")
    if interrupts:
        first = interrupts[0]
        return first.value if hasattr(first, "value") else dict(first)

    snapshot = app.get_state(config)
    for task in snapshot.tasks:
        if getattr(task, "interrupts", None):
            return task.interrupts[0].value
    return {}


# ── Демонстрація трьох HITL-сценаріїв: approve / edit / reject ────────────────

def run_hitl_demos() -> None:
    """Проганяє всі 3 сценарії HITL зі збереженням у спільному agent_state.db."""
    llm = create_llm()
    saver, conn = create_sqlite_saver(DB_PATH)
    app = build_hitl_graph(llm=llm, checkpointer=saver, verbose=True)

    # ── СЦЕНАРІЙ 1: APPROVE (2 кроки: бюджет -> ризиковий tool -> підтвердження) ──
    print(f"\n{'=' * 78}")
    print("HITL СЦЕНАРІЙ 1: APPROVE (розрахунок бюджету + підтвердження замовлення)")
    print(f"{'=' * 78}")
    cfg_approve = {"configurable": {"thread_id": "hitl-demo-approve"}}
    q_approve = (
        "Порахуй бюджет перерозмітки 4000 зображень bbox (8 об'єктів/кадр, $11/год, 15% QA) "
        "з pre-labeling, а потім оформи та відправ замовлення на перерозмітку партії DRONE-07 "
        "підряднику Vendor-Alpha з цим розрахованим бюджетом, пріоритетом high "
        "та причиною 'Провалено строгий QA-аудит (mean_iou=0.72, honeypot=0.84)'."
    )

    paused_1 = app.invoke(make_hitl_initial_state(q_approve), config=cfg_approve)
    payload_1 = _extract_interrupt_payload(paused_1, app, cfg_approve)
    state_1 = app.get_state(cfg_approve)
    print(f"\n[ПАУЗА interrupt()] next={state_1.next}")
    print(f"[Деталі для людини] {json.dumps(payload_1, ensure_ascii=False, indent=2)}")

    print("\n--> Рішення оператора: APPROVE")
    res_1 = app.invoke(
        Command(resume={"action": "approve", "reviewer": "andriy_dataops"}),
        config=cfg_approve,
    )
    print(f"\n[Підсумок APPROVE] tools={res_1['tool_history']} | approval_log={res_1['approval_log']}")
    print(f"Відповідь:\n{res_1['final_answer'][:600]}")

    time.sleep(8)

    # ── СЦЕНАРІЙ 2: EDIT (людина змінює параметри перед виконанням) ──
    print(f"\n{'=' * 78}")
    print("HITL СЦЕНАРІЙ 2: EDIT (людина вмикає pre-labeling, знижує бюджет і пріоритет)")
    print(f"{'=' * 78}")
    cfg_edit = {"configurable": {"thread_id": "hitl-demo-edit"}}
    q_edit = (
        "Відправ замовлення на перерозмітку партії DRONE-09 (4000 зображень, bbox, підрядник Vendor-Alpha, "
        "без pre-labeling, бюджет $758.97, пріоритет urgent, причина 'Неповна розмітка дрібних цілей')."
    )

    paused_2 = app.invoke(make_hitl_initial_state(q_edit), config=cfg_edit)
    payload_2 = _extract_interrupt_payload(paused_2, app, cfg_edit)
    print(f"\n[ПАУЗА interrupt()] Запропоновані агентом параметри:")
    print(json.dumps(payload_2.get("args", {}), ensure_ascii=False, indent=2))

    overrides = {
        "prelabeling_assist": True,
        "estimated_budget_usd": 326.30,
        "priority": "normal",
    }
    print(f"\n--> Рішення оператора: EDIT з overrides={overrides}")
    res_2 = app.invoke(
        Command(resume={"action": "edit", "overrides": overrides, "reviewer": "andriy_dataops"}),
        config=cfg_edit,
    )
    print(f"\n[Підсумок EDIT] tools={res_2['tool_history']} | executed={res_2['approval_log'][0]['executed']}")
    print(f"Фінальні параметри: {res_2['approval_log'][0]['final_args']}")
    print(f"Відповідь:\n{res_2['final_answer'][:600]}")

    time.sleep(8)

    # ── СЦЕНАРІЙ 3: REJECT (людина відхиляє платне замовлення згідно з DOC-05) ──
    print(f"\n{'=' * 78}")
    print("HITL СЦЕНАРІЙ 3: REJECT (людина скасовує платне замовлення — tool НЕ виконується)")
    print(f"{'=' * 78}")
    cfg_reject = {"configurable": {"thread_id": "hitl-demo-reject"}}
    q_reject = (
        "Оформи та відправ платне замовлення на перерозмітку партії DRONE-12 (3000 зображень, bbox, "
        "підрядник Vendor-Beta, без pre-labeling, бюджет $570.0, пріоритет urgent, "
        "причина 'Провал honeypot-тестів анотаторами підрядника')."
    )

    paused_3 = app.invoke(make_hitl_initial_state(q_reject), config=cfg_reject)
    payload_3 = _extract_interrupt_payload(paused_3, app, cfg_reject)
    print(f"\n[ПАУЗА interrupt()] {payload_3.get('summary')}")

    reject_reason = "Провал honeypot з вини підрядника — згідно з DOC-05 rework має бути за рахунок підрядника (0% оплати)."
    print(f"\n--> Рішення оператора: REJECT ({reject_reason})")
    res_3 = app.invoke(
        Command(resume={"action": "reject", "reason": reject_reason, "reviewer": "andriy_dataops"}),
        config=cfg_reject,
    )
    print(f"\n[Підсумок REJECT] tools={res_3['tool_history']} | executed={res_3['approval_log'][0]['executed']}")
    print(f"Відповідь:\n{res_3['final_answer'][:600]}")

    conn.close()
    print(f"\nУсі 3 HITL-сценарії завершено! Оновлено БД: {DB_PATH} ({DB_PATH.stat().st_size} байт)")


if __name__ == "__main__":
    run_hitl_demos()