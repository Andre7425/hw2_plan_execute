# Plan-and-Execute агент для MLOps та Computer Vision DataOps

## 1. Опис проєкту
Побудовано production-орієнтованого агента з архітектурою **Plan-and-Execute** на базі **LangGraph** для задач MLOps та Computer Vision DataOps (продовження та архітектурне розширення ReAct-агента з ДЗ №1).

На відміну від ReAct, де модель обирає наступну дію тактично на кожному кроці, агент спочатку генерує повний структурований план (`Plan`), виконує його крок за кроком через спеціалізований `executor`, а після кожного кроку `replanner` (`ReplanDecision`) оцінює прогрес і вирішує: продовжити (`continue`), скоригувати залишок плану (`replan`) або завершити виконання (`finish`).

Реалізовано три ключові production-механізми:
1. **Persistence (`SqliteSaver`):** збереження контрольних точок стану після кожного кроку у файл `agent_state.db` із відновленням перерваного виконання за `thread_id` та ізоляцією незалежних сесій.
2. **Agentic RAG (`ChromaDB`):** персистентна векторна база знань на 10 внутрішніх регламентів DataOps/MLOps (`DOC-01`–`DOC-10`) та інструмент `search_knowledge`, який агент викликає автономно лише для довідкових запитів.
3. **Human-in-the-Loop (`interrupt()` / `Command(resume=...)`):** детермінований вузол `approval_gate` перед ризиковим фінансово-операційним інструментом `dispatch_rework_order` із підтримкою сценаріїв `approve`, `edit` та `reject`.

---

## 2. Архітектура графа LangGraph

### 2.1. Базовий Plan-and-Execute граф (`plan_execute.py`)
```text
START ──► planner (with_structured_output: Plan)
             │
             ▼
         executor (1 крок плану -> SAFE_TOOLS + search_knowledge)
             │
             ▼
         replanner (with_structured_output: ReplanDecision)
             ├── continue / replan (до MAX_REPLANS=2) ──► executor
             └── finish (або всі кроки виконано)       ──► END
```

### 2.2. Розширений граф із HITL Approval Gate (`hitl.py`)
Маршрутизація після `executor`, `approval_gate` та `replanner` реалізована через **LangGraph Command API** (`Command(update=..., goto=...)`):

```text
START ──► planner ──► executor
                        ├── [безпечний tool] ──────────────────────────────────► replanner
                        └── [ризиковий tool] ──► approval_gate (interrupt) ────► replanner
                                                   ├── approve -> виконати з точними args
                                                   ├── edit    -> застосувати overrides + виконати
                                                   └── reject  -> НЕ виконувати, залогувати відмову
```

### 2.3. Ключові архітектурні рішення
- **Structured Outputs (Pydantic v2):**
  - `Plan(goal, steps)` — гарантує структурований непорожній список атомарних кроків у вузлі `planner`.
  - `ReplanDecision(action, updated_steps, reasoning, final_answer)` — формалізує переходи `continue` / `replan` / `finish` у вузлі `replanner`.
- **Захист від повторних LLM-викликів та OWASP ASI09:** `interrupt()` винесено в окремий детермінований вузол `approval_gate` без звернень до LLM. При відновленні через `Command(resume=...)` квота API не витрачається повторно, а оператор завжди бачить фактичний payload аргументів, які будуть передані в інструмент безпосередньо після підтвердження.
- **Стійкість до збоїв зовнішнього API (`invoke_with_retry`):** автоматичний exponential/header backoff для транзієнтних помилок Google Gemini API (`429 RESOURCE_EXHAUSTED`, `503 UNAVAILABLE`, `504 DEADLINE_EXCEEDED`, `500 INTERNAL`).
- **Заземлення фінальної відповіді (Ground Truth):** `replanner` формує `final_answer` виключно на фактичних результатах виконаних інструментів і цитує ідентифікатори документів (`[DOC-XX]`).

---

## 3. Доменні інструменти та база знань (Agentic RAG)

### 3.1. Інструменти (`tools.py` та `knowledge.py`)
| Інструмент | Категорія | Призначення |
|---|---|---|
| `estimate_gpu_vram` | Безпечний (read-only) | Розрахунок споживання GPU VRAM (ваги, оптимізатор, активації, CUDA overhead) і ризику OOM |
| `recommend_training_config` | Безпечний (read-only) | Підбір безпечного `micro_batch_size` та `gradient_accumulation_steps` у межах <=85% VRAM |
| `audit_annotation_batch` | Безпечний (read-only) | Автоматизований QA-аудит партії розмітки (`APPROVED` / `CONDITIONAL_REWORK` / `REJECTED`) |
| `estimate_labeling_budget` | Безпечний (read-only) | Розрахунок годин, людино-днів і бюджету (USD) на розмітку/перерозмітку з урахуванням pre-labeling |
| `search_knowledge` | Agentic RAG (read-only) | Семантичний пошук топ-K регламентів у `ChromaDB` із метаданими та pre-filter `access_tier="internal"` |
| `dispatch_rework_order` | **Ризиковий (HITL)** | Відправка платного замовлення на перерозмітку підряднику та блокування бюджету (тільки через `approval_gate`) |

### 3.2. База знань ChromaDB (`knowledge.py`)
Використано `chromadb.PersistentClient(path="./chroma_db")` із косинусною метрикою (`hnsw:space="cosine"`), ембедингами `all-MiniLM-L6-v2` та ідемпотентним завантаженням (`upsert`). До бази завантажено **10 внутрішніх регламентів**:

1. `DOC-01` — SLA-пороги QA-аудиту (`standard` vs `strict`) та правила приймання партій.
2. `DOC-02` — Політика санітизації OSD-оверлеїв на аналогових БПЛА-відео (запобігання shortcut learning).
3. `DOC-03` — Запобігання spatial та temporal leakage у відео-датасетах (обов'язковий Group Split).
4. `DOC-04` — Гайдлайн розмітки дрібних та перекритих об'єктів (VisDrone, ignore regions, SAHI).
5. `DOC-05` — Політика оплати перерозмітки (rework), відповідальність підрядника (0% оплати при провалі honeypot) та поріг HITL ($200).
6. `DOC-06` — Регламент напівавтоматичного pre-labeling (YOLO/SAM) і контроль confirmation bias.
7. `DOC-07` — Критерії вибору платформи розмітки: CVAT проти Label Studio.
8. `DOC-08` — Політика безпеки локального навчання на GPU 6–8 GB VRAM (ліміт 85%, fp16/bf16).
9. `DOC-09` — Стандарт експорту та edge-деплою моделей (ONNX, TensorRT, Jetson, квантизація).
10. `DOC-10` — Семантичне версіонування датасетів (`vMAJOR.MINOR.PATCH`), маніфести та імутабельність релізів.

---

## 4. Ризиковий інструмент та HITL Approval Flow (`hitl.py`)

**Ризиковий інструмент:** `dispatch_rework_order` виконує незворотну фінансово-операційну дію — формує замовлення на перерозмітку, призначає його підряднику та блокує бюджет у USD. Помилка LLM у параметрах (наприклад, запуск платної перерозмітки, коли провина лежить на підряднику, або відключення pre-labeling на 4000 кадрах) призводить до прямих фінансових втрат.

**Покроковий HITL-потік:**
1. `executor` визначає намір викликати `dispatch_rework_order`, не виконує його напряму, а зберігає параметри у `state["pending_action"]` і переводить граф у `approval_gate`.
2. `approval_gate` формує детермінований payload (назва інструменту, `risk_level="HIGH"`, повний словник аргументів, текстовий summary) і викликає `interrupt(payload)`.
3. LangGraph призупиняє граф і зберігає чекпоінт у `agent_state.db`.
4. Оператор переглядає деталі через `app.get_state(config)` / `__interrupt__` і відновлює граф через `Command(resume=...)`:
   - `approve`: інструмент виконується з підтвердженими аргументами, повертається `order_id` зі статусом `DISPATCHED`.
   - `edit`: до аргументів застосовуються `overrides` оператора, параметри повторно проходять Pydantic-валідацію, після чого замовлення відправляється.
   - `reject`: інструмент **не викликається** (`executed=False`), у `approval_log` і `results` записується причина відмови, а `replanner` завершує роботу зі звітом про скасування.

---

## 5. Інструкція запуску

1. Клонувати репозиторій та перейти в папку проєкту:
```bash
git clone https://github.com/Andre7425/hw2_plan_execute.git
cd hw2_plan_execute
```
2. Створити й активувати віртуальне середовище (рекомендовано Python 3.11 або 3.12):
```bash
python3.12 -m venv .venv_hw2
source .venv_hw2/bin/activate
```
3. Встановити залежності:
```bash
pip install -r requirements.txt
```
4. Налаштувати змінні оточення:
```bash
cp .env.example .env
# вставте власний GOOGLE_API_KEY у файл .env
```
5. Запустити перевірки та демонстрації послідовно:
```bash
# 1. Unit-тести Pydantic-схем та ризикового інструменту
python tools.py

# 2. Ініціалізація ChromaDB (10 документів) і тест семантичного пошуку
python knowledge.py

# 3. Plan-and-Execute + Agentic RAG + SqliteSaver persistence (генерує agent_state.db)
python plan_execute.py

# 4. Human-in-the-Loop: approve, edit, reject (дописує HITL-сесії в agent_state.db)
python hitl.py
```

---

## 6. Результати тестування та аналіз

### 6.1. Зведена таблиця демонстраційних прогонів (`gemini-3.1-flash-lite`)

| Модуль / Сценарій | `thread_id` | Кроків плану | Викликані інструменти | Ключовий результат |
|---|---|---|---|---|
| `plan_execute.py` — Демо 1 (RAG only) | `demo-rag-only` | 2 | `search_knowledge` x 2 | Автономно обрав лише базу знань, процитував `[DOC-02]` і `[DOC-03]` |
| `plan_execute.py` — Демо 2 (Tools only) | `demo-tools-only` | 2 | `estimate_gpu_vram`, `recommend_training_config` | Виявив `OOM_EXCEEDED` (7.45 GB > 6 GB) та підібрав безпечний конфіг без звернення до RAG |
| `plan_execute.py` — Демо 3 (Persistence) | `session-persist-001` | 3 (пауза на 1/3) | `audit_annotation_batch`, `search_knowledge`, `estimate_labeling_budget` | Зупинка після кроку 1, закриття SQLite, успішне відновлення з `agent_state.db` (`next=('replanner',)`) і завершення |
| `plan_execute.py` — Демо 4 (Ізоляція) | `session-independent-999` | — | — | Порожній стан `{}`; стани попередніх тредів збережені незалежно |
| `hitl.py` — Сценарій 1 (`APPROVE`) | `hitl-demo-approve` | 2 | `estimate_labeling_budget`, `dispatch_rework_order` | Зупинка в `approval_gate` -> підтвердження -> `RWK-DRONE-07-20261129201759` (`$326.30`, `DISPATCHED`) |
| `hitl.py` — Сценарій 2 (`EDIT`) | `hitl-demo-edit` | 1 | `dispatch_rework_order` | Зміна параметрів оператором (`$758.97 -> $326.30`, `urgent -> normal`, `prelabeling=True`) -> `RWK-DRONE-09-20261129201811` |
| `hitl.py` — Сценарій 3 (`REJECT`) | `hitl-demo-reject` | 1 | `[]` (`executed=False`) | Оператор відхилив оплату `$570.0` за `DOC-05`; ризиковий tool не виконано |

Результуючий файл персистентності: `agent_state.db` (`495 616` байт), містить усі чекпоінти 6 робочих тредів.

### 6.2. Інженерний аналіз та спостереження
1. **Plan-and-Execute проти ReAct (ДЗ №1):** попередня декомпозиція у `planner` зробила виконання комбінованих задач (аудит -> перевірка політики в RAG -> розрахунок бюджету -> замовлення) значно передбачуванішим. У Демо 3 та HITL Сценарії 1 агент чітко передав числові результати першого кроку (`4000` кадрів `REJECTED`, бюджет `$326.30`) у наступні кроки без втрати цілі.
2. **Якість маршрутизації Agentic RAG:** чіткий docstring у `search_knowledge` (явно вказано, коли використовувати базу знань і коли НЕ використовувати) забезпечив 100% точність вибору між RAG і числовими інструментами в Демо 1, Демо 2 та Демо 3.
3. **Особливість мультимовних ембедингів у ChromaDB:** базова модель `all-MiniLM-L6-v2` оптимізована переважно під англійську мову, тому на україномовному запиті про оплату rework цільовий `DOC-05` потрапляв на 2-ге місце (`sim=0.421`). Видача `top_k=3` повністю компенсувала це на етапі retrieval — `replanner` безпомилково знайшов і процитував `[DOC-05]`. У продакшні для українських регламентів варто замінити ембединги на мультимовні (`multilingual-e5-large` або `BGE-M3`) та додати Hybrid Search (BM25 + dense) із cross-encoder reranker.
4. **Надійність API-шару:** під час прогону серії багатокрокових запитів на Free Tier виникали транзієнтні помилки `429` та `504 DEADLINE_EXCEEDED`. Розширення `invoke_with_retry` на коди `429/503/504/500` і винесення `interrupt()` у вузол без викликів LLM забезпечили стабільне проходження всіх сценаріїв.

---

## 7. Структура проєкту
- `tools.py` — 4 безпечні MLOps/CV-інструменти + ризиковий `dispatch_rework_order` із Pydantic v2 валідацією та unit-тестами
- `knowledge.py` — персистентна база знань у ChromaDB (10 документів `DOC-01`–`DOC-10`) і RAG-інструмент `search_knowledge`
- `plan_execute.py` — LangGraph граф `planner -> executor -> replanner`, `Plan`/`ReplanDecision`, `SqliteSaver` persistence і 4 демонстраційні сценарії
- `hitl.py` — HITL-граф із вузлом `approval_gate` (`interrupt`/`Command(resume=...)`) та демонстрацією `approve`, `edit`, `reject`
- `agent_state.db` — файл SQLite зі збереженими чекпоінтами всіх прогонів (артефакт здачі)
- `requirements.txt` — прямі залежності проєкту
- `.env.example` — шаблон змінних оточення (без API-ключів)
- `README.md` — документація архітектури, інструкція запуску та аналіз результатів
