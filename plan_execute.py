"""
Plan-and-Execute агент у LangGraph (Завдання 1, 2, 3):
- Три вузли: planner -> executor -> replanner -> (executor | END),
- Structured outputs: Pydantic-моделі Plan та ReplanDecision,
- Persistence через SqliteSaver (файл agent_state.db, відновлення за thread_id),
- Agentic RAG: автономний вибір між search_knowledge (ChromaDB) та доменними tools.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import time
from pathlib import Path
from typing import Annotated, Any, Callable, Literal, Optional, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field, field_validator

from knowledge import search_knowledge
from tools import SAFE_TOOLS

# Завантажуємо .env поруч із файлом
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

DB_PATH = BASE_DIR / "agent_state.db"
MAX_REPLANS = 2


# ── Pydantic-моделі для Structured Outputs (Завдання 1) ───────────────────────

class Plan(BaseModel):
    """Структурований план виконання задачі, згенерований вузлом planner."""

    goal: str = Field(description="Стисле формулювання головної цілі користувача.")
    steps: list[str] = Field(
        description=(
            "Упорядкований список із 1–5 конкретних атомарних кроків для досягнення цілі. "
            "Кожен крок має містити дію та назву очікуваного інструменту."
        )
    )

    @field_validator("steps")
    @classmethod
    def validate_steps_non_empty(cls, v: list[str]) -> list[str]:
        cleaned = [s.strip() for s in v if s and s.strip()]
        if not cleaned:
            raise ValueError("План має містити щонайменше 1 крок.")
        return cleaned[:6]


class ReplanDecision(BaseModel):
    """Рішення вузла replanner після виконання чергового кроку."""

    action: Literal["continue", "replan", "finish"] = Field(
        description=(
            "'continue' — залишкові кроки плану актуальні, перейти до наступного; "
            "'replan' — потрібно змінити залишкові кроки на основі нових даних чи помилки; "
            "'finish' — головну ціль вже повністю досягнуто або подальші кроки не потрібні."
        )
    )
    updated_steps: Optional[list[str]] = Field(
        default=None,
        description="Оновлений список ТІЛЬКИ залишкових кроків (заповнювати лише при action='replan').",
    )
    reasoning: str = Field(
        description="Коротке обґрунтування прийнятого рішення українською мовою."
    )
    final_answer: Optional[str] = Field(
        default=None,
        description=(
            "Повна фінальна відповідь користувачу українською мовою на основі отриманих результатів "
            "(обов'язково заповнити, якщо action='finish')."
        ),
    )


# ── Стан графа LangGraph ──────────────────────────────────────────────────────

class PlanExecuteState(TypedDict):
    """Спільний стан Plan-and-Execute графа."""

    messages: Annotated[list[BaseMessage], add_messages]
    goal: str
    plan: list[str]
    current_step: int
    results: list[str]
    tool_history: list[str]
    replan_count: int
    completed: bool
    final_answer: str


# ── Допоміжні функції LLM, retry та SQLite ────────────────────────────────────

def extract_text(content: Any) -> str:
    """Безпечно дістає текст із content (підтримує str та list[dict] від Gemini)."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "\n".join(parts).strip()
    return str(content).strip()


def create_llm(model_name: Optional[str] = None) -> ChatGoogleGenerativeAI:
    """Ініціалізує Google Gemini LLM із .env."""
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise EnvironmentError("Не знайдено GOOGLE_API_KEY у .env або змінних середовища.")

    selected_model = (model_name or os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")).strip()
    kwargs: dict[str, Any] = {
        "model": selected_model,
        "google_api_key": api_key,
        "timeout": 60,
        "max_retries": 0,  # Повторами 429/503 керує invoke_with_retry
    }
    # Для моделей сімейства Gemini 3 зберігаємо дефолтну температуру (1.0)
    if not selected_model.startswith("gemini-3"):
        kwargs["temperature"] = 0.1

    return ChatGoogleGenerativeAI(**kwargs)


def invoke_with_retry(fn: Callable[[], Any], max_retries: int = 3) -> Any:
    """Виконує виклик LLM із автоматичним backoff при HTTP 429 / 503."""
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as exc:
            err = str(exc)
            transient = any(
                code in err
                for code in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE", "504", "DEADLINE_EXCEEDED", "500", "INTERNAL")
            )
            if not transient or attempt >= max_retries:
                raise
            match = re.search(r"(?:retry in|retryDelay['\"]?:\s*['\"]?)(\d+(?:\.\d+)?)s", err, re.IGNORECASE)
            delay = float(match.group(1)) + 2.0 if match else 15.0 * (attempt + 1)
            if delay > 90.0:
                raise RuntimeError(f"Перевищено денну квоту API (очікування {delay:.0f}с).") from exc
            print(
                f"  [retry] Отримано 429/503 від API. Пауза {delay:.1f}с "
                f"(спроба {attempt + 2}/{max_retries + 1})...",
                flush=True,
            )
            time.sleep(delay)


def create_sqlite_saver(db_path: Path | str = DB_PATH) -> tuple[SqliteSaver, sqlite3.Connection]:
    """Створює файловий SqliteSaver (не :memory:) для persistence між запусками."""
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    saver = SqliteSaver(conn)
    saver.setup()
    return saver, conn


def format_tools_catalog(tools: list[Any]) -> str:
    """Формує короткий довідник доступних інструментів для промпту Planner."""
    lines = []
    for t in tools:
        first_doc_line = (t.description or "").strip().splitlines()[0]
        lines.append(f"- {t.name}: {first_doc_line}")
    return "\n".join(lines)


# ── Побудова Plan-and-Execute графа LangGraph ─────────────────────────────────

def build_plan_execute_graph(
    llm: Optional[ChatGoogleGenerativeAI] = None,
    tools: Optional[list[Any]] = None,
    checkpointer: Optional[Any] = None,
    interrupt_after: Optional[list[str]] = None,
    verbose: bool = True,
):
    """Збирає та компілює LangGraph Plan-and-Execute (planner -> executor -> replanner)."""
    base_llm = llm or create_llm()
    active_tools = tools if tools is not None else [*SAFE_TOOLS, search_knowledge]
    tools_by_name = {t.name: t for t in active_tools}
    tools_catalog = format_tools_catalog(active_tools)

    planner_llm = base_llm.with_structured_output(Plan)
    replanner_llm = base_llm.with_structured_output(ReplanDecision)
    executor_llm = base_llm.bind_tools(active_tools)

    # ── Вузол 1: Planner ──────────────────────────────────────────────────────
    def planner_node(state: PlanExecuteState) -> dict:
        user_msgs = [extract_text(m.content) for m in state["messages"] if isinstance(m, HumanMessage)]
        user_query = user_msgs[-1] if user_msgs else ""

        prompt = (
            "Ти — архітектор MLOps / Computer Vision DataOps. Склади чіткий покроковий план "
            "для вирішення запиту користувача.\n\n"
            f"Доступні інструменти:\n{tools_catalog}\n\n"
            "Правила планування:\n"
            "1. Створи мінімально достатній план (1–4 конкретні кроки). Не додавай зайвих кроків.\n"
            "2. Для довідкових питань про правила, SLA, OSD, data leakage, політику rework, CVAT/Label Studio — "
            "плануй виклик search_knowledge.\n"
            "3. Для числових розрахунків (VRAM, batch_size, QA-аудит, бюджет) — плануй відповідний числовий tool, "
            "НЕ використовуй search_knowledge без потреби.\n"
            "4. Для комбінованих задач поєднуй кроки послідовно (кожен крок = 1 логічна дія).\n\n"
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
            "messages": [AIMessage(content=f"Складено план ({len(plan.steps)} кроків): {plan.steps}")],
        }

    # ── Вузол 2: Executor ─────────────────────────────────────────────────────
    def executor_node(state: PlanExecuteState) -> dict:
        step_idx = state.get("current_step", 0)
        plan = state.get("plan", [])

        if step_idx >= len(plan):
            return {"completed": True}

        step_text = plan[step_idx]
        prev_results = "\n".join(state.get("results", [])) or "(поки немає виконаних кроків)"
        user_msgs = [extract_text(m.content) for m in state["messages"] if isinstance(m, HumanMessage)]
        user_query = user_msgs[-1] if user_msgs else ""

        prompt = (
            "Ти — виконавець (Executor) одного кроку плану MLOps/CV-агента.\n"
            f"Оригінальний запит користувача: {user_query}\n"
            f"Попередні результати:\n{prev_results}\n\n"
            f"Поточний крок ({step_idx + 1}/{len(plan)}): {step_text}\n\n"
            "Обов'язково виклич потрібний інструмент із точними параметрами із запиту чи попередніх результатів. "
            "Заборонено вигадувати цифри або правила без виклику відповідного інструменту."
        )

        if verbose:
            print(f"  [executor] Крок {step_idx + 1}/{len(plan)}: {step_text}", flush=True)

        response: AIMessage = invoke_with_retry(
            lambda: executor_llm.invoke([HumanMessage(content=prompt)])
        )

        step_outputs: list[str] = []
        called_tools: list[str] = []

        if response.tool_calls:
            for tc in response.tool_calls:
                t_name = str(tc.get("name", "unknown"))
                t_args = tc.get("args", {}) or {}
                called_tools.append(t_name)
                tool_fn = tools_by_name.get(t_name)

                if tool_fn is None:
                    out = f"Помилка: невідомий інструмент '{t_name}'"
                else:
                    try:
                        out = str(tool_fn.invoke(t_args))
                    except Exception as exc:
                        out = f"Помилка валідації/виконання {t_name}: {exc}"

                step_outputs.append(f"{t_name}({json.dumps(t_args, ensure_ascii=False)}) -> {out}")
                if verbose:
                    print(f"    -> tool {t_name}: {out[:160]}{'...' if len(out) > 160 else ''}", flush=True)
        else:
            text_out = extract_text(response.content)
            step_outputs.append(text_out or "(виконано без виклику інструментів)")
            if verbose:
                print(f"    -> без tool: {step_outputs[0][:140]}", flush=True)

        step_summary = f"Крок {step_idx + 1} [{step_text}]: " + " | ".join(step_outputs)
        return {
            "current_step": step_idx + 1,
            "results": [*state.get("results", []), step_summary],
            "tool_history": [*state.get("tool_history", []), *called_tools],
            "messages": [AIMessage(content=step_summary)],
        }

    # ── Вузол 3: Replanner ────────────────────────────────────────────────────
    def replanner_node(state: PlanExecuteState) -> dict:
        plan = state.get("plan", [])
        step_idx = state.get("current_step", 0)
        results = state.get("results", [])
        replan_count = state.get("replan_count", 0)
        remaining = plan[step_idx:]

        user_msgs = [extract_text(m.content) for m in state["messages"] if isinstance(m, HumanMessage)]
        user_query = user_msgs[-1] if user_msgs else ""
        results_block = "\n".join(results) or "(немає)"

        # Якщо всі кроки плану виконано — синтезуємо фінальну заземлену відповідь
        if not remaining:
            synth_prompt = (
                "Усі кроки плану виконано. Сформуй повну, структуровану фінальну відповідь користувачу "
                "українською мовою ВИКЛЮЧНО на основі фактичних результатів інструментів (GROUND TRUTH).\n"
                "Цитуй ID документів (наприклад, [DOC-02], [DOC-05]), якщо використовувався search_knowledge, "
                "та наводь точні цифри без вигадок.\n\n"
                f"Запит користувача: {user_query}\n"
                f"Фактичні результати кроків:\n{results_block}"
            )
            final_msg: AIMessage = invoke_with_retry(
                lambda: base_llm.invoke([HumanMessage(content=synth_prompt)])
            )
            final_text = extract_text(final_msg.content)
            if verbose:
                print("  [replanner] Усі кроки виконано -> action=finish", flush=True)
            return {
                "completed": True,
                "final_answer": final_text,
                "messages": [AIMessage(content=final_text)],
            }

        # Є залишкові кроки — просимо replanner оцінити прогрес через ReplanDecision
        prompt = (
            "Ти — Replanner у Plan-and-Execute агенті. Оціни прогрес і прийми рішення.\n\n"
            f"Запит користувача: {user_query}\n"
            f"Ціль: {state.get('goal', '')}\n"
            f"Повний план: {plan}\n"
            f"Виконано кроків: {step_idx}/{len(plan)}\n"
            f"Отримані результати (GROUND TRUTH):\n{results_block}\n"
            f"Залишкові кроки: {remaining}\n"
            f"Уже виконано перепланувань: {replan_count}/{MAX_REPLANS}\n\n"
            "Правила прийняття рішення:\n"
            "- Обери 'continue', якщо залишкові кроки ще потрібні й актуальні для повної відповіді.\n"
            "- Обери 'replan' і задай updated_steps (тільки нові залишкові кроки), якщо попередній результат "
            "показав помилку, умову (наприклад, партію APPROVED і rework не потрібен, або OOM і треба змінити підхід).\n"
            "- Обери 'finish' і заповни final_answer (українською, з усіма цифрами й цитатами DOC-XX), "
            "ТІЛЬКИ якщо на всі частини запиту користувача вже отримано фактичні дані."
        )

        decision: ReplanDecision = invoke_with_retry(
            lambda: replanner_llm.invoke([HumanMessage(content=prompt)])
        )

        if verbose:
            print(
                f"  [replanner] action={decision.action} | причина: {decision.reasoning}",
                flush=True,
            )

        if decision.action == "finish":
            answer = decision.final_answer or results_block
            return {
                "completed": True,
                "final_answer": answer,
                "messages": [AIMessage(content=answer)],
            }

        if decision.action == "replan" and decision.updated_steps and replan_count < MAX_REPLANS:
            # Зберігаємо вже виконані кроки в історії плану і підставляємо нові залишкові
            new_plan = [*plan[:step_idx], *decision.updated_steps]
            if verbose:
                print(f"  [replanner] Нові залишкові кроки: {decision.updated_steps}", flush=True)
            return {
                "plan": new_plan,
                "replan_count": replan_count + 1,
                "messages": [
                    AIMessage(
                        content=f"Перепланування ({decision.reasoning}): нові кроки {decision.updated_steps}"
                    )
                ],
            }

        # action == 'continue' (або вичерпано MAX_REPLANS)
        return {}

    # ── Router ────────────────────────────────────────────────────────────────
    def should_continue(state: PlanExecuteState) -> Literal["executor", "__end__"]:
        if state.get("completed"):
            return "__end__"
        return "executor"

    # Збірка графа
    graph = StateGraph(PlanExecuteState)
    graph.add_node("planner", planner_node)
    graph.add_node("executor", executor_node)
    graph.add_node("replanner", replanner_node)

    graph.add_edge(START, "planner")
    graph.add_edge("planner", "executor")
    graph.add_edge("executor", "replanner")
    graph.add_conditional_edges(
        "replanner",
        should_continue,
        {"executor": "executor", "__end__": END},
    )

    compile_kwargs: dict[str, Any] = {}
    if checkpointer is not None:
        compile_kwargs["checkpointer"] = checkpointer
    if interrupt_after is not None:
        compile_kwargs["interrupt_after"] = interrupt_after

    return graph.compile(**compile_kwargs)


def make_initial_state(query: str) -> PlanExecuteState:
    """Формує коректний початковий стан для нового запиту."""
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
    }


# ── Демонстрація Завдань 1, 2, 3 ──────────────────────────────────────────────

def run_demos() -> None:
    """Повна демонстрація: Agentic RAG, Plan-and-Execute, SqliteSaver crash/resume і thread isolation."""
    # Очищуємо старий файл БД для чистої демонстрації з нуля
    if DB_PATH.exists():
        DB_PATH.unlink()

    llm = create_llm()
    saver, conn = create_sqlite_saver(DB_PATH)
    app = build_plan_execute_graph(llm=llm, checkpointer=saver, verbose=True)

    # ── ДЕМО 1 (Завдання 3 — Agentic RAG: агент сам обирає базу знань ChromaDB) ──
    print(f"\n{'=' * 78}")
    print("ДЕМО 1 (Agentic RAG -> тільки база знань ChromaDB, без числових tools)")
    print(f"{'=' * 78}")
    cfg_rag = {"configurable": {"thread_id": "demo-rag-only"}}
    q1 = (
        "Які наші правила санітизації OSD-оверлеїв на аналогових БПЛА-відео та "
        "чому заборонено робити random train/val split по кадрах відео?"
    )
    res1 = app.invoke(make_initial_state(q1), config=cfg_rag)
    print(f"\n[Підсумок ДЕМО 1] tools={res1['tool_history']} | кроків={res1['current_step']}")
    print(f"Відповідь:\n{res1['final_answer'][:600]}")

    time.sleep(8)

    # ── ДЕМО 2 (Завдання 3 — контраст: агент обирає числові tools, НЕ базу знань) ──
    print(f"\n{'=' * 78}")
    print("ДЕМО 2 (Agentic Routing -> тільки числові tools, без звернення до RAG)")
    print(f"{'=' * 78}")
    cfg_calc = {"configurable": {"thread_id": "demo-tools-only"}}
    q2 = (
        "Оціни споживання VRAM для навчання yolo11l у 1024x1024 (fp16, batch_size=8) "
        "на RTX 2060 (6 GB VRAM), а потім підбери безпечну конфігурацію для ефективного батчу 16."
    )
    res2 = app.invoke(make_initial_state(q2), config=cfg_calc)
    print(f"\n[Підсумок ДЕМО 2] tools={res2['tool_history']} | кроків={res2['current_step']}")
    print(f"Відповідь:\n{res2['final_answer'][:600]}")

    conn.close()
    time.sleep(8)

    # ── ДЕМО 3 (Завдання 1 + 2: Складний план + Зупинка посередині + Перезапуск процесу) ──
    print(f"\n{'=' * 78}")
    print("ДЕМО 3 (Persistence: зупинка після Кроку 1 -> перезапуск БД -> відновлення по thread_id)")
    print(f"{'=' * 78}")
    cfg_persist = {"configurable": {"thread_id": "session-persist-001"}}
    q3 = (
        "Проведи строгий QA-аудит партії DRONE-07 (4000 зображень, перевірено 450, "
        "mean_iou=0.72, honeypot_accuracy=0.84, missing_label_rate=0.06). "
        "Перевір у внутрішній базі знань політику оплати rework при REJECTED, а потім "
        "порахуй бюджет повної перерозмітки bbox (8 об'єктів/кадр, ставка $11/год, 15% QA) з pre-labeling."
    )

    # Етап 3А: запускаємо граф із примусовою зупинкою після першого виконання executor
    print("\n--- Етап 3А: Перший запуск (імітація зупинки процесу після Кроку 1) ---")
    saver_part1, conn_part1 = create_sqlite_saver(DB_PATH)
    app_part1 = build_plan_execute_graph(
        llm=llm,
        checkpointer=saver_part1,
        interrupt_after=["executor"],
        verbose=True,
    )
    app_part1.invoke(make_initial_state(q3), config=cfg_persist)
    paused_state = app_part1.get_state(cfg_persist)
    print(
        f"\n[ЗУПИНКА ПРОЦЕСУ] Збережено у {DB_PATH.name}: "
        f"current_step={paused_state.values['current_step']}/{len(paused_state.values['plan'])}, "
        f"next_node={paused_state.next}, виконано tools={paused_state.values['tool_history']}"
    )
    conn_part1.close()  # Імітуємо повне завершення процесу

    time.sleep(8)

    # Етап 3Б: новий процес відкриває agent_state.db і відновлює виконання з того самого місця
    print("\n--- Етап 3Б: Перезапуск процесу та відновлення з agent_state.db ---")
    saver_part2, conn_part2 = create_sqlite_saver(DB_PATH)
    app_part2 = build_plan_execute_graph(
        llm=llm,
        checkpointer=saver_part2,
        verbose=True,
    )
    restored = app_part2.get_state(cfg_persist)
    print(
        f"[ВІДНОВЛЕНО З БД] thread_id='session-persist-001' | "
        f"step={restored.values['current_step']}/{len(restored.values['plan'])} | "
        f"next={restored.next} | збережених results={len(restored.values['results'])}"
    )

    # Передаємо None — LangGraph продовжує прямо з останнього checkpoint!
    res3 = app_part2.invoke(None, config=cfg_persist)
    print(
        f"\n[Підсумок ДЕМО 3] tools={res3['tool_history']} | "
        f"кроків={res3['current_step']} | replans={res3['replan_count']}"
    )
    print(f"Відповідь:\n{res3['final_answer'][:750]}")

    # ── ДЕМО 4 (Незалежність сесій по thread_id) ──
    print(f"\n{'=' * 78}")
    print("ДЕМО 4 (Перевірка ізоляції різних thread_id у agent_state.db)")
    print(f"{'=' * 78}")
    cfg_fresh = {"configurable": {"thread_id": "session-independent-999"}}
    s_old = app_part2.get_state(cfg_persist).values
    s_rag = app_part2.get_state(cfg_rag).values
    s_new = app_part2.get_state(cfg_fresh).values

    print(f"thread 'session-persist-001'  -> completed={s_old.get('completed')}, tools={s_old.get('tool_history')}")
    print(f"thread 'demo-rag-only'        -> completed={s_rag.get('completed')}, tools={s_rag.get('tool_history')}")
    print(f"thread 'session-independent'  -> порожній стан: {s_new}")

    conn_part2.close()
    print(f"\nГотово! Файл persistence збережено: {DB_PATH} ({DB_PATH.stat().st_size} байт)")


if __name__ == "__main__":
    run_demos()