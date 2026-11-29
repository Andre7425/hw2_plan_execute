"""
Модуль Agentic RAG на базі ChromaDB (PersistentClient).
Містить базу знань із 10 доменних регламентів MLOps / Computer Vision DataOps
та інструмент search_knowledge з Pydantic v2 валідацією і цитуванням джерел.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import chromadb
from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict, Field, field_validator


CHROMA_DIR = Path(__file__).resolve().parent / "chroma_db"
COLLECTION_NAME = "mlops_dataops_knowledge"


# ── База знань: 10 доменних регламентів MLOps / CV DataOps ────────────────────
KNOWLEDGE_DOCUMENTS: list[dict[str, str]] = [
    {
        "id": "DOC-01",
        "category": "qa_sla",
        "title": "SLA-пороги QA-аудиту розмітки та правила приймання партій",
        "version": "2.1",
        "access_tier": "internal",
        "content": (
            "Стандарт якості розмітки (QA SLA) визначає два режими приймання партій: standard та strict. "
            "У режимі standard вимагається mean_iou >= 0.75, точність на контрольних honeypot-кадрах >= 0.85, "
            "частка пропущених об'єктів (missing_label_rate / False Negatives) <= 5% та покриття QA-перевіркою >= 5%. "
            "У режимі strict для критичних CV-пайплайнів пороги підвищено: mean_iou >= 0.85, honeypot_accuracy >= 0.92, "
            "missing_label_rate <= 2% та вибірка QA >= 10%. Якщо порушено один поріг за пройдених honeypot-тестів, "
            "партія отримує статус CONDITIONAL_REWORK (часткова перерозмітка 15–35%); при провалі honeypot або 2+ порогів — REJECTED (100% rework)."
        ),
    },
    {
        "id": "DOC-02",
        "category": "osd_sanitization",
        "title": "Політика санітизації OSD-оверлеїв на аналогових БПЛА-відео",
        "version": "1.4",
        "access_tier": "internal",
        "content": (
            "Аналогові відеопотоки з БПЛА та FPV-дронів містять статичні й динамічні OSD-оверлеї "
            "(телеметрія напруги батареї, висота, азимут, перехрестя прицілу, таймкоди). "
            "Залишати OSD без обробки заборонено, оскільки нейромережа вивчає паразитні кореляції (shortcut learning) "
            "і прив'язується до специфічного шрифту чи положення телеметрії конкретного дрона. "
            "Просте зафарбовування чорними прямокутниками створює штучні контрастні границі; замість цього використовується "
            "профільна санітизація (osd_profiles.yaml) з локальним inpainting або маскуванням на етапі intake до передачі в розмітку."
        ),
    },
    {
        "id": "DOC-03",
        "category": "data_leakage",
        "title": "Запобігання spatial та temporal leakage у відео-датасетах",
        "version": "2.0",
        "access_tier": "internal",
        "content": (
            "Випадкове розбиття (random train/val/test split) по окремих кадрах відео суворо заборонене в CV-проєктах. "
            "Сусідні кадри з одного польоту або локації майже ідентичні, що спричиняє temporal і spatial leakage та "
            "штучно завищує mAP на валідації на 15–30% без реальної генералізації. "
            "Обов'язковим стандартом є Group Split за ідентифікатором місії, відеофайлу (video_id) та географічної локації. "
            "Крім того, під час вибірки кадрів із відео застосовується мінімальний інтервал відбору (sampling stride) або перцептивна дедуплікація (pHash)."
        ),
    },
    {
        "id": "DOC-04",
        "category": "annotation_guidelines",
        "title": "Гайдлайн розмітки дрібних та частково перекритих об'єктів",
        "version": "1.8",
        "access_tier": "internal",
        "content": (
            "Для аерофотозйомки та датасетів типу VisDrone bounding box має щільно охоплювати видиму частину об'єкта "
            "з похибкою не більше 2 пікселів без захоплення зайвого фону. "
            "Об'єкти розміром менше 6x6 пікселів, які неможливо впевнено класифікувати навіть у контексті сусідніх кадрів, "
            "позначаються ігнорованою областю (ignore region), щоб не генерувати хибні штрафи градієнта. "
            "Якщо об'єкт перекритий більш ніж на 50%, обов'язково проставляється атрибут occluded=true, а для інференсу дрібних цілей "
            "у високій роздільній здатності рекомендовано тайлінг SAHI (Slicing Aided Hyper Inference)."
        ),
    },
    {
        "id": "DOC-05",
        "category": "rework_policy",
        "title": "Політика оплати перерозмітки (Rework), тарифи та Approval Gate",
        "version": "3.0",
        "access_tier": "internal",
        "content": (
            "Фінансова відповідальність за перерозмітку (rework policy) залежить від причини відхилення партії. "
            "Якщо партію REJECTED через порушення чинних інструкцій або провал honeypot-тестів анотаторами підрядника, "
            "перерозмітка виконується за рахунок підрядника (0% додаткової оплати) або зі знижкою 50% за SLA-договором. "
            "Якщо перерозмітка викликана зміною гайдлайнів чи додаванням нових класів з боку ML-команди, вона оплачується на 100% за погодженим тарифом. "
            "Будь-яке платне замовлення на перерозмітку (dispatch_rework_order) є ризиковою дією та вимагає обов'язкового Human-in-the-Loop підтвердження менеджера DataOps, "
            "особливо коли бюджет перевищує 200 USD або обрано пріоритет high/urgent."
        ),
    },
    {
        "id": "DOC-06",
        "category": "prelabeling_workflow",
        "title": "Регламент напівавтоматичного pre-labeling (YOLO / SAM)",
        "version": "1.5",
        "access_tier": "internal",
        "content": (
            "Використання pre-labeling через базові моделі детекції (YOLOv7/YOLO11) та сегментації (SAM ViT-H) "
            "скорочує час ручної розмітки приблизно на 60% для bbox та полігонів. "
            "Однак автоматичні прогнози не дозволяється переносити в еталонний датасет без 100% візуальної верифікації анотатором "
            "через ризик confirmation bias (коли анотатор сліпо підтверджує неточні або пропущені моделлю бокси). "
            "Для виявлення confirmation bias у кожну pre-labeled партію інжектується 5–10% контрольних honeypot-кадрів із навмисно внесеними похибками."
        ),
    },
    {
        "id": "DOC-07",
        "category": "tooling_choice",
        "title": "Вибір платформи розмітки: CVAT проти Label Studio",
        "version": "1.3",
        "access_tier": "internal",
        "content": (
            "CVAT рекомендовано обирати для задач комп'ютерного зору з довгими відеопотоками, трекінгом об'єктів, "
            "інтерполяцією рамок між ключовими кадрами та локальним GPU-авторозмічуванням через Nuclio serverless-функції (YOLO, SAM). "
            "Label Studio краще підходить для event-driven DataOps-пайплайнів із гнучкими вебхуками (webhooks), "
            "інтеграцією з S3/MinIO, кастомними XML-інтерфейсами QA-рев'ю та мультимодальними проєктами (текст + зображення + класифікація). "
            "У гібридному процесі відео первинно трекають у CVAT, а фінальний QA-аудит і маршрутизацію rework виконують через Label Studio."
        ),
    },
    {
        "id": "DOC-08",
        "category": "gpu_training_policy",
        "title": "Політика безпеки локального навчання на GPU (6–8 GB VRAM)",
        "version": "1.6",
        "access_tier": "internal",
        "content": (
            "Під час навчання CV-моделей на локальних ноутбучних або десктопних GPU з обмеженою пам'яттю (наприклад, RTX 2060 6 GB VRAM) "
            "максимальна цільова утилізація VRAM не повинна перевищувати 85%, щоб залишався буфер на піки валідації та уникнення помилки OOM. "
            "Замість максимального фізичного batch_size слід використовувати mixed precision (fp16 на архітектурі Turing, bf16 на Ampere+) "
            "у комбінації з gradient accumulation для досягнення потрібного ефективного батчу. "
            "Довготривалі прогони на максимальному завантаженні ноутбучної GPU не рекомендовані через перегрів і термальний тротлінг; для великих експериментів використовують хмарні T4/L4/A100."
        ),
    },
    {
        "id": "DOC-09",
        "category": "edge_deployment",
        "title": "Стандарт експорту та edge-деплою моделей (ONNX, TensorRT, Jetson)",
        "version": "1.7",
        "access_tier": "internal",
        "content": (
            "Перед розгортанням CV-моделі на edge-пристроях (NVIDIA Jetson, Raspberry Pi) ваги PyTorch обов'язково експортуються у формат ONNX (best.onnx) "
            "із фіксацією opset та перевіркою паритету точності (допустиме падіння mAP@0.5 не більше 0.3% на контрольній вибірці). "
            "Для NVIDIA Jetson подальша оптимізація виконується через TensorRT у точності FP16 або INT8 із використанням репрезентативного калібрувального датасету. "
            "Квантизація INT4 застосовується виключно для режиму inference і не підтримується для повноцінного тренування детекторів."
        ),
    },
    {
        "id": "DOC-10",
        "category": "dataops_governance",
        "title": "Версіонування датасетів, аудит змін та імутабельність релізів",
        "version": "2.2",
        "access_tier": "internal",
        "content": (
            "Кожен затверджений реліз датасету отримує семантичну версію vMAJOR.MINOR.PATCH: MAJOR змінюється при зміні списку класів або гайдлайнів, "
            "MINOR — при додаванні нових затверджених партій, PATCH — при виправленні помилок розмітки (rework). "
            "Реліз супроводжується файлом dataset_manifest.json із кількістю кадрів, розподілом класів, SHA-256 хешами файлів та результатами QA-аудиту. "
            "Опубліковані версії датасетів є незмінними (immutable): перезаписувати існуючий батч без підвищення версії заборонено для забезпечення відтворюваності експериментів."
        ),
    },
]


_collection_cache: Optional[chromadb.Collection] = None


def get_knowledge_collection(
    persist_dir: Path | str = CHROMA_DIR,
    collection_name: str = COLLECTION_NAME,
) -> chromadb.Collection:
    """Ініціалізує PersistentClient ChromaDB та ідемпотентно завантажує базу знань."""
    global _collection_cache
    if _collection_cache is not None and str(persist_dir) == str(CHROMA_DIR):
        return _collection_cache

    persist_path = Path(persist_dir)
    persist_path.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=str(persist_path))
    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    # Ідемпотентне завантаження (upsert) усіх документів із метаданими
    collection.upsert(
        ids=[doc["id"] for doc in KNOWLEDGE_DOCUMENTS],
        documents=[f"{doc['title']}. {doc['content']}" for doc in KNOWLEDGE_DOCUMENTS],
        metadatas=[
            {
                "doc_id": doc["id"],
                "category": doc["category"],
                "title": doc["title"],
                "version": doc["version"],
                "access_tier": doc["access_tier"],
            }
            for doc in KNOWLEDGE_DOCUMENTS
        ],
    )

    if str(persist_dir) == str(CHROMA_DIR):
        _collection_cache = collection
    return collection


# ── Pydantic-схема та RAG-інструмент search_knowledge ─────────────────────────

class SearchKnowledgeInput(BaseModel):
    """Схема вхідних параметрів для семантичного пошуку у базі знань DataOps."""

    model_config = ConfigDict(str_strip_whitespace=True)

    query: str = Field(
        description=(
            "Пошуковий запит до внутрішньої бази знань DataOps/MLOps "
            "(правила, SLA, гайдлайни розмітки, OSD, data leakage, rework policy, CVAT/Label Studio, edge-деплой)."
        )
    )
    top_k: int = Field(
        default=3,
        description="Кількість найрелевантніших документів для повернення (від 1 до 5, рекомендовано 3).",
    )

    @field_validator("query")
    @classmethod
    def validate_query(cls, v: str) -> str:
        if len(v) < 3:
            raise ValueError("Пошуковий запит має містити мінімум 3 символи.")
        return v

    @field_validator("top_k")
    @classmethod
    def validate_top_k(cls, v: int) -> int:
        if not 1 <= v <= 5:
            raise ValueError("top_k має бути в межах від 1 до 5.")
        return v


@tool(args_schema=SearchKnowledgeInput)
def search_knowledge(query: str, top_k: int = 3) -> str:
    """Пошук внутрішніх регламентів, SLA-порогів, гайдлайнів і стандартів у базі знань ChromaDB.

    Використовуйте цей інструмент, коли потрібна довідкова інформація, правила,
    політики оплати rework, стандарти санітизації OSD, правила запобігання data leakage,
    порівняння CVAT vs Label Studio, вимоги до edge-деплою або версіонування датасетів.
    НЕ використовуйте цей інструмент для числових розрахунків VRAM, бюджету або
    проведення аудиту конкретної партії — для цього є спеціалізовані інструменти.

    Returns:
        JSON-рядок зі списком топ-K релевантних документів із ID для цитування.
    """
    collection = get_knowledge_collection()

    # Pre-filter за access_tier як базовий елемент контролю доступу (OWASP LLM09)
    results = collection.query(
        query_texts=[query],
        n_results=top_k,
        where={"access_tier": "internal"},
    )

    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    hits = []
    for doc_text, meta, dist in zip(docs, metas, distances):
        # Для cosine space: similarity ≈ 1 - distance
        similarity = round(max(0.0, 1.0 - float(dist)), 3)
        hits.append(
            {
                "doc_id": meta.get("doc_id"),
                "title": meta.get("title"),
                "category": meta.get("category"),
                "version": meta.get("version"),
                "similarity": similarity,
                "content": doc_text,
            }
        )

    return json.dumps(
        {"query": query, "hits_count": len(hits), "documents": hits},
        ensure_ascii=False,
    )


# ── Автономний unit-тест бази знань та пошуку ─────────────────────────────────
if __name__ == "__main__":
    col = get_knowledge_collection()
    print(f"ChromaDB ініціалізовано: {col.count()} документів у {CHROMA_DIR}")

    # Тест валідації
    try:
        SearchKnowledgeInput(query="ok", top_k=3)
        raise AssertionError("Очікувалась ValidationError для короткого запиту")
    except ValueError as err:
        print(f"[OK] Валідація короткого query спрацювала: {str(err).splitlines()[0]}")

    # Тестові семантичні запити
    test_queries = [
        "Як боротися з OSD оверлеями на аналогових відео БПЛА?",
        "Хто оплачує rework при REJECTED і коли потрібен HITL?",
        "Чому не можна робити random train val split на відео кадрах?",
    ]

    for q in test_queries:
        print(f"\nЗапит: {q}")
        raw = search_knowledge.invoke({"query": q, "top_k": 3})
        parsed = json.loads(raw)
        for h in parsed["documents"]:
            print(f"  - [{h['doc_id']} | v{h['version']} | sim={h['similarity']}] {h['title']}")

    print("\nУсі перевірки knowledge.py пройдено успішно.")