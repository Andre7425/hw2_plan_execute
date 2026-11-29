"""
Доменні інструменти (tools) для MLOps / Computer Vision Plan-and-Execute агента.
Включають:
- 4 безпечні (read-only) інструменти розрахунків та QA-аудиту,
- 1 ризиковий інструмент (dispatch_rework_order), що вимагає підтвердження людини (HITL).
Усі параметри валідуються через Pydantic v2 (Field, field_validator, model_validator).
"""

from __future__ import annotations

import json
import math
import re
from datetime import datetime, timezone
from typing import Literal

from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


# ── Довідник архітектур Computer Vision ───────────────────────────────────────
CV_MODEL_SPECS: dict[str, dict[str, float | str]] = {
    "yolo11n": {"params_m": 2.6, "act_mb_per_img_640_fp32": 115.0, "task": "detection"},
    "yolo11s": {"params_m": 9.4, "act_mb_per_img_640_fp32": 240.0, "task": "detection"},
    "yolo11m": {"params_m": 20.1, "act_mb_per_img_640_fp32": 430.0, "task": "detection"},
    "yolo11l": {"params_m": 25.3, "act_mb_per_img_640_fp32": 580.0, "task": "detection"},
    "yolov8m": {"params_m": 25.9, "act_mb_per_img_640_fp32": 460.0, "task": "detection"},
    "rtdetr_l": {"params_m": 32.0, "act_mb_per_img_640_fp32": 650.0, "task": "detection"},
    "efficientnet_b0": {"params_m": 5.3, "act_mb_per_img_640_fp32": 180.0, "task": "classification"},
    "efficientnet_b4": {"params_m": 19.3, "act_mb_per_img_640_fp32": 490.0, "task": "classification"},
    "resnet50": {"params_m": 25.6, "act_mb_per_img_640_fp32": 360.0, "task": "classification"},
    "sam_vit_b": {"params_m": 91.0, "act_mb_per_img_640_fp32": 820.0, "task": "segmentation"},
    "sam_vit_h": {"params_m": 636.0, "act_mb_per_img_640_fp32": 2100.0, "task": "segmentation"},
}

BYTES_PER_PARAM: dict[str, float] = {
    "fp32": 4.0,
    "fp16": 2.0,
    "bf16": 2.0,
    "int4": 0.5,
}


def _compute_vram_breakdown(
    model_name: str,
    mode: Literal["train", "inference"],
    precision: Literal["fp32", "fp16", "bf16", "int4"],
    batch_size: int,
    img_size: int,
    gpu_vram_gb: float,
) -> dict:
    """Детермінований розрахунок споживання GPU VRAM."""
    spec = CV_MODEL_SPECS[model_name]
    params_m = float(spec["params_m"])
    base_act_mb = float(spec["act_mb_per_img_640_fp32"])

    bytes_pp = BYTES_PER_PARAM[precision]
    weights_gb = (params_m * 1e6 * bytes_pp) / (1024**3)

    resolution_scale = (img_size / 640.0) ** 2
    precision_act_scale = (
        0.55 if precision in ("fp16", "bf16") else (0.35 if precision == "int4" else 1.0)
    )

    if mode == "train":
        opt_and_grad_bytes = 16.0 if precision in ("fp16", "bf16") else 12.0
        optimizer_and_grad_gb = (params_m * 1e6 * opt_and_grad_bytes) / (1024**3)
        activations_gb = (base_act_mb * batch_size * resolution_scale * precision_act_scale) / 1024.0
        cuda_overhead_gb = 0.65
    else:
        optimizer_and_grad_gb = 0.0
        activations_gb = (
            base_act_mb * 0.22 * batch_size * resolution_scale * precision_act_scale
        ) / 1024.0
        cuda_overhead_gb = 0.45

    total_vram_gb = weights_gb + optimizer_and_grad_gb + activations_gb + cuda_overhead_gb
    utilization_pct = (total_vram_gb / gpu_vram_gb) * 100.0
    fits = total_vram_gb <= gpu_vram_gb

    if utilization_pct <= 80.0:
        status = "SAFE"
    elif utilization_pct <= 95.0:
        status = "TIGHT_HEADROOM"
    elif utilization_pct <= 100.0:
        status = "HIGH_OOM_RISK"
    else:
        status = "OOM_EXCEEDED"

    return {
        "model_name": model_name,
        "mode": mode,
        "precision": precision,
        "batch_size": batch_size,
        "img_size": img_size,
        "gpu_vram_gb": round(gpu_vram_gb, 2),
        "breakdown_gb": {
            "weights_gb": round(weights_gb, 3),
            "optimizer_and_grad_gb": round(optimizer_and_grad_gb, 3),
            "activations_gb": round(activations_gb, 3),
            "cuda_overhead_gb": round(cuda_overhead_gb, 3),
        },
        "total_vram_gb": round(total_vram_gb, 2),
        "free_vram_gb": round(gpu_vram_gb - total_vram_gb, 2),
        "utilization_pct": round(utilization_pct, 1),
        "fits_in_gpu": fits,
        "status": status,
    }


# ══════════════════════════════════════════════════════════════════════════════
# TOOL 1: Оцінка споживання GPU VRAM
# ══════════════════════════════════════════════════════════════════════════════

class EstimateVramInput(BaseModel):
    """Схема параметрів для оцінки споживання GPU VRAM."""

    model_config = ConfigDict(str_strip_whitespace=True)

    model_name: str = Field(
        description="Назва CV-моделі. Доступні: " + ", ".join(sorted(CV_MODEL_SPECS.keys()))
    )
    mode: Literal["train", "inference"] = Field(
        default="train",
        description="Режим запуску: 'train' або 'inference'.",
    )
    precision: Literal["fp32", "fp16", "bf16", "int4"] = Field(
        default="fp16",
        description="Точність: fp32, fp16, bf16 або int4 (int4 лише для inference).",
    )
    batch_size: int = Field(
        default=16,
        description="Розмір батчу (ціле число від 1 до 512).",
    )
    img_size: int = Field(
        default=640,
        description="Роздільна здатність квадратного входу (128–2048, кратна 32).",
    )
    gpu_vram_gb: float = Field(
        default=6.0,
        description="Доступна відеопам'ять GPU в ГБ (2.0–192.0).",
    )

    @field_validator("model_name")
    @classmethod
    def validate_model_name(cls, v: str) -> str:
        normalized = v.lower().replace("-", "_").replace(" ", "_")
        if normalized not in CV_MODEL_SPECS:
            allowed = ", ".join(sorted(CV_MODEL_SPECS.keys()))
            raise ValueError(f"Невідома модель '{v}'. Доступні: {allowed}.")
        return normalized

    @field_validator("batch_size")
    @classmethod
    def validate_batch_size(cls, v: int) -> int:
        if not 1 <= v <= 512:
            raise ValueError("batch_size має бути в діапазоні 1–512.")
        return v

    @field_validator("img_size")
    @classmethod
    def validate_img_size(cls, v: int) -> int:
        if not 128 <= v <= 2048 or v % 32 != 0:
            raise ValueError("img_size має бути в межах 128–2048 та кратним 32.")
        return v

    @field_validator("gpu_vram_gb")
    @classmethod
    def validate_gpu_vram(cls, v: float) -> float:
        if not 2.0 <= v <= 192.0:
            raise ValueError("gpu_vram_gb має бути в межах 2.0–192.0 ГБ.")
        return v

    @model_validator(mode="after")
    def validate_precision_for_mode(self) -> "EstimateVramInput":
        if self.mode == "train" and self.precision == "int4":
            raise ValueError("Точність 'int4' не підтримується для навчання CV-моделей. Оберіть fp16/bf16/fp32.")
        return self


@tool(args_schema=EstimateVramInput)
def estimate_gpu_vram(
    model_name: str,
    mode: Literal["train", "inference"] = "train",
    precision: Literal["fp32", "fp16", "bf16", "int4"] = "fp16",
    batch_size: int = 16,
    img_size: int = 640,
    gpu_vram_gb: float = 6.0,
) -> str:
    """Розрахувати споживання GPU VRAM для навчання або інференсу CV-моделі.

    Використовуйте для числових розрахунків VRAM та перевірки ризику OOM.
    НЕ використовуйте для пошуку текстових правил чи політик (для цього є search_knowledge).
    """
    result = _compute_vram_breakdown(
        model_name=model_name,
        mode=mode,
        precision=precision,
        batch_size=batch_size,
        img_size=img_size,
        gpu_vram_gb=gpu_vram_gb,
    )
    return json.dumps(result, ensure_ascii=False)


# ══════════════════════════════════════════════════════════════════════════════
# TOOL 2: Підбір безпечної конфігурації навчання
# ══════════════════════════════════════════════════════════════════════════════

class RecommendConfigInput(BaseModel):
    """Схема параметрів для підбору безпечної конфігурації навчання."""

    model_config = ConfigDict(str_strip_whitespace=True)

    model_name: str = Field(description="Назва CV-моделі зі списку підтримуваних.")
    gpu_vram_gb: float = Field(description="Обсяг відеопам'яті цільової GPU в ГБ (2.0–192.0).")
    img_size: int = Field(default=640, description="Роздільна здатність (128–2048, кратна 32).")
    target_effective_batch_size: int = Field(
        default=16,
        description="Цільовий ефективний batch_size (1–256).",
    )
    prefer_bf16: bool = Field(
        default=False,
        description="True для Ampere+ (RTX 30xx/40xx, A100/L4), False для Turing (RTX 2060/T4).",
    )

    @field_validator("model_name")
    @classmethod
    def validate_model_name(cls, v: str) -> str:
        normalized = v.lower().replace("-", "_").replace(" ", "_")
        if normalized not in CV_MODEL_SPECS:
            raise ValueError(f"Невідома модель '{v}'.")
        return normalized

    @field_validator("gpu_vram_gb")
    @classmethod
    def validate_vram(cls, v: float) -> float:
        if not 2.0 <= v <= 192.0:
            raise ValueError("gpu_vram_gb має бути в межах 2.0–192.0 ГБ.")
        return v

    @field_validator("img_size")
    @classmethod
    def validate_img_size(cls, v: int) -> int:
        if not 128 <= v <= 2048 or v % 32 != 0:
            raise ValueError("img_size має бути в діапазоні 128–2048 та кратним 32.")
        return v

    @field_validator("target_effective_batch_size")
    @classmethod
    def validate_eff_batch(cls, v: int) -> int:
        if not 1 <= v <= 256:
            raise ValueError("target_effective_batch_size має бути в межах 1–256.")
        return v


@tool(args_schema=RecommendConfigInput)
def recommend_training_config(
    model_name: str,
    gpu_vram_gb: float,
    img_size: int = 640,
    target_effective_batch_size: int = 16,
    prefer_bf16: bool = False,
) -> str:
    """Підібрати безпечний micro_batch_size та gradient_accumulation_steps під ліміт VRAM (<=85%)."""
    precision: Literal["bf16", "fp16"] = "bf16" if prefer_bf16 else "fp16"
    safe_limit_gb = gpu_vram_gb * 0.85

    candidates = sorted(
        {
            b
            for b in (1, 2, 4, 8, 16, 32, 64, 128, target_effective_batch_size)
            if b <= target_effective_batch_size
        },
        reverse=True,
    )

    chosen_batch = None
    chosen_vram = None
    for b in candidates:
        est = _compute_vram_breakdown(
            model_name=model_name,
            mode="train",
            precision=precision,
            batch_size=b,
            img_size=img_size,
            gpu_vram_gb=gpu_vram_gb,
        )
        if est["total_vram_gb"] <= safe_limit_gb:
            chosen_batch = b
            chosen_vram = est
            break

    if chosen_batch is None or chosen_vram is None:
        fallback = _compute_vram_breakdown(
            model_name=model_name,
            mode="train",
            precision=precision,
            batch_size=1,
            img_size=img_size,
            gpu_vram_gb=gpu_vram_gb,
        )
        reduced_img = max(320, (img_size // 2) - ((img_size // 2) % 32))
        payload = {
            "feasible_at_requested_resolution": False,
            "model_name": model_name,
            "gpu_vram_gb": gpu_vram_gb,
            "safe_vram_limit_gb": round(safe_limit_gb, 2),
            "min_batch1_vram_gb": fallback["total_vram_gb"],
            "recommendations": [
                f"Зменшити img_size з {img_size} до {reduced_img} пікселів.",
                "Перейти на легшу архітектуру (yolo11n або yolo11s).",
                "Використати хмарну GPU (>=16 GB VRAM).",
            ],
        }
        return json.dumps(payload, ensure_ascii=False)

    grad_accum = math.ceil(target_effective_batch_size / chosen_batch)
    payload = {
        "feasible_at_requested_resolution": True,
        "model_name": model_name,
        "gpu_vram_gb": gpu_vram_gb,
        "safe_vram_limit_gb": round(safe_limit_gb, 2),
        "recommended_config": {
            "precision": precision,
            "img_size": img_size,
            "micro_batch_size": chosen_batch,
            "gradient_accumulation_steps": grad_accum,
            "actual_effective_batch_size": chosen_batch * grad_accum,
            "num_workers": 4 if gpu_vram_gb <= 8.0 else 8,
            "pin_memory": True,
        },
        "expected_vram_gb": chosen_vram["total_vram_gb"],
        "expected_utilization_pct": chosen_vram["utilization_pct"],
    }
    return json.dumps(payload, ensure_ascii=False)


# ══════════════════════════════════════════════════════════════════════════════
# TOOL 3: QA-аудит партії розмітки (DataOps)
# ══════════════════════════════════════════════════════════════════════════════

class AuditAnnotationBatchInput(BaseModel):
    """Схема вхідних параметрів для QA-аудиту партії розмітки."""

    model_config = ConfigDict(str_strip_whitespace=True)

    batch_id: str = Field(description="Ідентифікатор партії розмітки (наприклад, 'DRONE-07').")
    total_images: int = Field(description="Загальна кількість зображень у партії (> 0).")
    reviewed_images: int = Field(description="Кількість перевірених у QA зображень (> 0 і <= total_images).")
    mean_iou: float = Field(description="Середній IoU анотацій (0.0–1.0).")
    honeypot_accuracy: float = Field(description="Точність на контрольних honeypot-кадрах (0.0–1.0).")
    missing_label_rate: float = Field(description="Частка пропущених об'єктів FN (0.0–1.0).")
    strict_mode: bool = Field(
        default=False,
        description="True для критичних пайплайнів (IoU >= 0.85, honeypot >= 0.92, FN <= 2%).",
    )

    @field_validator("batch_id")
    @classmethod
    def validate_batch_id(cls, v: str) -> str:
        if len(v) < 3 or not re.match(r"^[A-Za-z0-9_-]+$", v):
            raise ValueError("batch_id має містити >= 3 символи (латиниця, цифри, '-' або '_').")
        return v.upper()

    @field_validator("total_images", "reviewed_images")
    @classmethod
    def validate_positive_counts(cls, v: int) -> int:
        if v <= 0:
            raise ValueError("Кількість зображень має бути більшою за 0.")
        return v

    @field_validator("mean_iou", "honeypot_accuracy", "missing_label_rate")
    @classmethod
    def validate_unit_interval(cls, v: float) -> float:
        if not 0.0 <= v <= 1.0:
            raise ValueError("Метрики мають бути в діапазоні [0.0, 1.0].")
        return v

    @model_validator(mode="after")
    def validate_review_subset(self) -> "AuditAnnotationBatchInput":
        if self.reviewed_images > self.total_images:
            raise ValueError("reviewed_images не може перевищувати total_images.")
        return self


@tool(args_schema=AuditAnnotationBatchInput)
def audit_annotation_batch(
    batch_id: str,
    total_images: int,
    reviewed_images: int,
    mean_iou: float,
    honeypot_accuracy: float,
    missing_label_rate: float,
    strict_mode: bool = False,
) -> str:
    """Провести автоматизований QA-аудит партії розмітки CV-датасету.

    Повертає вердикт (APPROVED / CONDITIONAL_REWORK / REJECTED), список порушених
    SLA-порогів та оцінку кількості кадрів, які потрібно перерозмітити.
    """
    thresholds = (
        {"min_iou": 0.85, "min_honeypot": 0.92, "max_missing": 0.02, "min_sample_pct": 10.0}
        if strict_mode
        else {"min_iou": 0.75, "min_honeypot": 0.85, "max_missing": 0.05, "min_sample_pct": 5.0}
    )

    sample_coverage_pct = (reviewed_images / total_images) * 100.0
    failed_gates: list[str] = []

    if sample_coverage_pct < thresholds["min_sample_pct"]:
        failed_gates.append(f"Недостатня вибірка QA: {sample_coverage_pct:.1f}% < {thresholds['min_sample_pct']}%")
    if mean_iou < thresholds["min_iou"]:
        failed_gates.append(f"Низький mean_iou: {mean_iou:.2f} < {thresholds['min_iou']}")
    if honeypot_accuracy < thresholds["min_honeypot"]:
        failed_gates.append(f"Провалено honeypot-тести: {honeypot_accuracy:.2f} < {thresholds['min_honeypot']}")
    if missing_label_rate > thresholds["max_missing"]:
        failed_gates.append(f"Зависока частка пропусків: {missing_label_rate:.2%} > {thresholds['max_missing']:.2%}")

    if not failed_gates:
        verdict = "APPROVED"
        rework_fraction = 0.0
    elif len(failed_gates) == 1 and honeypot_accuracy >= thresholds["min_honeypot"]:
        verdict = "CONDITIONAL_REWORK"
        rework_fraction = min(0.35, max(0.15, missing_label_rate * 2.5))
    else:
        verdict = "REJECTED"
        rework_fraction = 1.0

    estimated_rework_images = int(math.ceil(total_images * rework_fraction))

    payload = {
        "batch_id": batch_id,
        "mode": "strict" if strict_mode else "standard",
        "verdict": verdict,
        "sample_coverage_pct": round(sample_coverage_pct, 2),
        "thresholds": thresholds,
        "failed_gates": failed_gates,
        "estimated_rework_images": estimated_rework_images,
        "rework_pct": round(rework_fraction * 100.0, 1),
    }
    return json.dumps(payload, ensure_ascii=False)


# ══════════════════════════════════════════════════════════════════════════════
# TOOL 4: Оцінка бюджету та часу на розмітку / перерозмітку
# ══════════════════════════════════════════════════════════════════════════════

class EstimateLabelingBudgetInput(BaseModel):
    """Схема параметрів для розрахунку бюджету та годин розмітки."""

    model_config = ConfigDict(str_strip_whitespace=True)

    num_images: int = Field(description="Кількість зображень для розмітки або перерозмітки (1–1_000_000).")
    avg_objects_per_image: float = Field(
        default=5.0,
        description="Середня кількість об'єктів на 1 зображенні (0.1–200.0).",
    )
    annotation_type: Literal["classification", "bbox", "polygon", "keypoints"] = Field(
        default="bbox",
        description="Тип розмітки: classification, bbox, polygon або keypoints.",
    )
    prelabeling_assist: bool = Field(
        default=False,
        description="True, якщо використовується pre-labeling (YOLO/SAM), що скорочує час розмітки на 60%.",
    )
    qa_review_pct: float = Field(
        default=15.0,
        description="Відсоток кадрів, що проходять QA-перевірку (0.0–100.0).",
    )
    hourly_rate_usd: float = Field(
        default=10.0,
        description="Погодинна ставка анотатора/QA в USD (1.0–500.0).",
    )

    @field_validator("num_images")
    @classmethod
    def validate_num_images(cls, v: int) -> int:
        if not 1 <= v <= 1_000_000:
            raise ValueError("num_images має бути в межах 1–1_000_000.")
        return v

    @field_validator("avg_objects_per_image")
    @classmethod
    def validate_avg_objects(cls, v: float) -> float:
        if not 0.1 <= v <= 200.0:
            raise ValueError("avg_objects_per_image має бути в межах 0.1–200.0.")
        return v

    @field_validator("qa_review_pct")
    @classmethod
    def validate_qa_pct(cls, v: float) -> float:
        if not 0.0 <= v <= 100.0:
            raise ValueError("qa_review_pct має бути в межах 0.0–100.0.")
        return v

    @field_validator("hourly_rate_usd")
    @classmethod
    def validate_hourly_rate(cls, v: float) -> float:
        if not 1.0 <= v <= 500.0:
            raise ValueError("hourly_rate_usd має бути в межах 1.0–500.0 USD.")
        return v


@tool(args_schema=EstimateLabelingBudgetInput)
def estimate_labeling_budget(
    num_images: int,
    avg_objects_per_image: float = 5.0,
    annotation_type: Literal["classification", "bbox", "polygon", "keypoints"] = "bbox",
    prelabeling_assist: bool = False,
    qa_review_pct: float = 15.0,
    hourly_rate_usd: float = 10.0,
) -> str:
    """Розрахувати орієнтовний час та бюджет (USD) на розмітку або перерозмітку датасету."""
    timing_sec: dict[str, tuple[float, float]] = {
        "classification": (4.0, 0.0),
        "bbox": (3.0, 7.0),
        "polygon": (5.0, 25.0),
        "keypoints": (5.0, 18.0),
    }

    base_img_sec, per_obj_sec = timing_sec[annotation_type]
    sec_per_image = base_img_sec + (avg_objects_per_image * per_obj_sec)

    assist_multiplier = 0.40 if prelabeling_assist else 1.0
    labeling_hours = (num_images * sec_per_image * assist_multiplier) / 3600.0

    qa_images = num_images * (qa_review_pct / 100.0)
    qa_hours = (qa_images * sec_per_image * 0.35) / 3600.0

    total_hours = labeling_hours + qa_hours
    total_cost_usd = total_hours * hourly_rate_usd

    payload = {
        "num_images": num_images,
        "annotation_type": annotation_type,
        "avg_objects_per_image": avg_objects_per_image,
        "prelabeling_assist": prelabeling_assist,
        "qa_review_pct": qa_review_pct,
        "hourly_rate_usd": hourly_rate_usd,
        "labeling_hours": round(labeling_hours, 2),
        "qa_hours": round(qa_hours, 2),
        "total_hours": round(total_hours, 2),
        "estimated_cost_usd": round(total_cost_usd, 2),
        "cost_per_image_usd": round(total_cost_usd / num_images, 4),
        "annotator_days_6h": round(total_hours / 6.0, 2),
    }
    return json.dumps(payload, ensure_ascii=False)


# ══════════════════════════════════════════════════════════════════════════════
# TOOL 5 (РИЗИКОВИЙ ДЛЯ HITL): Відправка платного замовлення на перерозмітку
# ══════════════════════════════════════════════════════════════════════════════

class DispatchReworkOrderInput(BaseModel):
    """Схема параметрів для відправки замовлення на перерозмітку батчу (РИЗИКОВА ДІЯ)."""

    model_config = ConfigDict(str_strip_whitespace=True)

    batch_id: str = Field(description="Ідентифікатор партії для перерозмітки (наприклад, 'DRONE-07').")
    vendor_name: str = Field(description="Назва підрядника або внутрішньої команди (наприклад, 'Vendor-Alpha').")
    images_count: int = Field(description="Кількість зображень, що відправляються на перерозмітку (> 0).")
    annotation_type: Literal["classification", "bbox", "polygon", "keypoints"] = Field(
        default="bbox",
        description="Тип розмітки у замовленні.",
    )
    prelabeling_assist: bool = Field(
        default=True,
        description="Чи активувати автоматичний pre-labeling (YOLO/SAM) перед видачею задач анотаторам.",
    )
    estimated_budget_usd: float = Field(
        description="Погоджений бюджет замовлення в USD (> 0 і <= 500_000)."
    )
    priority: Literal["normal", "high", "urgent"] = Field(
        default="normal",
        description="Пріоритет виконання замовлення: normal, high або urgent.",
    )
    reason: str = Field(description="Коротка причина відправки партії на перерозмітку (мін. 5 символів).")

    @field_validator("batch_id")
    @classmethod
    def validate_batch_id(cls, v: str) -> str:
        if len(v) < 3 or not re.match(r"^[A-Za-z0-9_-]+$", v):
            raise ValueError("batch_id має містити >= 3 символи (латиниця, цифри, '-' або '_').")
        return v.upper()

    @field_validator("vendor_name")
    @classmethod
    def validate_vendor(cls, v: str) -> str:
        if len(v) < 2:
            raise ValueError("vendor_name має містити мінімум 2 символи.")
        return v

    @field_validator("images_count")
    @classmethod
    def validate_images_count(cls, v: int) -> int:
        if not 1 <= v <= 1_000_000:
            raise ValueError("images_count має бути в діапазоні 1–1_000_000.")
        return v

    @field_validator("estimated_budget_usd")
    @classmethod
    def validate_budget(cls, v: float) -> float:
        if not 0.0 < v <= 500_000.0:
            raise ValueError("estimated_budget_usd має бути більшим за 0 і не перевищувати 500 000 USD.")
        return round(v, 2)

    @field_validator("reason")
    @classmethod
    def validate_reason(cls, v: str) -> str:
        if len(v) < 5:
            raise ValueError("Причина перерозмітки має містити мінімум 5 символів.")
        return v


@tool(args_schema=DispatchReworkOrderInput)
def dispatch_rework_order(
    batch_id: str,
    vendor_name: str,
    images_count: int,
    estimated_budget_usd: float,
    reason: str,
    annotation_type: Literal["classification", "bbox", "polygon", "keypoints"] = "bbox",
    prelabeling_assist: bool = True,
    priority: Literal["normal", "high", "urgent"] = "normal",
) -> str:
    """Відправити платне замовлення на перерозмітку батчу підряднику (РИЗИКОВА НЕЗВОРОТНА ДІЯ).

    Викликайте цей інструмент ТІЛЬКИ тоді, коли користувач явно просить оформити/відправити
    замовлення на перерозмітку (rework order), скинути статуси задач і заблокувати бюджет.
    Потребує підтвердження людини (Human-in-the-Loop) перед виконанням.
    """
    timestamp = datetime.now(tz=timezone.utc)
    order_id = f"RWK-{batch_id}-{timestamp.strftime('%Y%m%d%H%M%S')}"

    payload = {
        "order_id": order_id,
        "status": "DISPATCHED",
        "batch_id": batch_id,
        "vendor_name": vendor_name,
        "images_count": images_count,
        "annotation_type": annotation_type,
        "prelabeling_assist": prelabeling_assist,
        "locked_budget_usd": round(estimated_budget_usd, 2),
        "priority": priority,
        "reason": reason,
        "dispatched_at_utc": timestamp.isoformat(),
    }
    return json.dumps(payload, ensure_ascii=False)


# ── Реєстри інструментів ──────────────────────────────────────────────────────
SAFE_TOOLS = [
    estimate_gpu_vram,
    recommend_training_config,
    audit_annotation_batch,
    estimate_labeling_budget,
]

RISKY_TOOLS = [
    dispatch_rework_order,
]

RISKY_TOOL_NAMES: set[str] = {t.name for t in RISKY_TOOLS}
ALL_DOMAIN_TOOLS = SAFE_TOOLS + RISKY_TOOLS


# ── Автономні unit-тести ──────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=== 1. Тести Pydantic-валідації (очікувані помилки) ===")
    invalid_cases = [
        ("int4 у train", lambda: EstimateVramInput(model_name="yolo11n", mode="train", precision="int4")),
        ("reviewed > total", lambda: AuditAnnotationBatchInput(
            batch_id="DRONE-07", total_images=100, reviewed_images=150,
            mean_iou=0.8, honeypot_accuracy=0.9, missing_label_rate=0.02,
        )),
        ("Нульовий бюджет у rework order", lambda: DispatchReworkOrderInput(
            batch_id="DRONE-07", vendor_name="Vendor-Alpha", images_count=1000,
            estimated_budget_usd=0.0, reason="Провалено IoU",
        )),
        ("Коротка причина у rework order", lambda: DispatchReworkOrderInput(
            batch_id="DRONE-07", vendor_name="Vendor-Alpha", images_count=1000,
            estimated_budget_usd=350.0, reason="bad",
        )),
    ]

    for label, fn in invalid_cases:
        try:
            fn()
            raise AssertionError(f"Очікувалась ValidationError для: {label}")
        except ValueError as err:
            first_line = str(err).splitlines()[0]
            print(f"[OK] {label} -> перехоплено: {first_line}")

    print("\n=== 2. Тест ризикового інструменту dispatch_rework_order ===")
    order = dispatch_rework_order.invoke(
        {
            "batch_id": "drone-07",
            "vendor_name": "Vendor-Alpha",
            "images_count": 4000,
            "annotation_type": "bbox",
            "prelabeling_assist": True,
            "estimated_budget_usd": 326.30,
            "priority": "high",
            "reason": "Провалено строгий QA-аудит: mean_iou=0.72, honeypot=0.84",
        }
    )
    print("dispatch_rework_order:", order)
    print("\nУсі перевірки tools.py пройдено успішно.")