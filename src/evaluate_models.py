"""Evaluate all 5 ML models with strict validation-based selection and locking (Phase 2).

Workflow (Plan V2.1, Section 5.2.1 & Section 6):
  Stage A (Validation & Locking — BEFORE opening test.csv or vn_hue_zeroshot_50.csv):
    - Score all 5 saved models (4 classical TF-IDF + fine-tuned XLM-R) on val.csv.
    - Measure real 1,000-message CPU inference latency for all 5 models + GPU latency for XLM-R.
    - Join 5-fold CV mean/std ONLY for classical models that ran CV (NaN for XLM-R).
    - Select and lock best model strictly by validation F1-macro -> Recall(help_shelter) -> lower CPU latency.
    - Persist results/ml/val_comparison.csv and results/ml/best_model.json.

  Stage B (Locked Final Test Evaluation):
    - Open test.csv (3,884 rows) and evaluate all 5 models -> results/ml/test_comparison.csv.
    - Save confusion matrices & classification reports -> results/ml/confusion_matrices_test.json.
    - Export locked best model's predictions + 5 class probabilities -> data/processed/test_predictions_best.csv.
    - Record SHA-256 of predictions and report tier-3 recall -> results/ml/triage_metrics.csv.

  Stage C (Auxiliary 50-Sentence Vietnamese Hue Zero-Shot Evaluation):
    - Evaluate XLM-R (and the locked model too if different) on data/raw/vn_hue_zeroshot_50.csv.
    - Never use test or Vietnamese results to change model selection.
    - Persist results/ml/vn_zeroshot_results.csv and results/ml/vn_zeroshot_predictions.csv.

  Stage D (Figures ml_01..ml_05 at 300 DPI):
    - Export 5 publication-quality figures to results/figures/.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import get_font_names
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.config import (
    ALL_MODEL_NAMES,
    BEST_MODEL_META_PATH,
    CLASSICAL_MODEL_NAMES,
    CLASSICAL_MODELS_DIR,
    CV_RESULTS_PATH,
    ID_TO_LABEL,
    LABEL_BASE_PRIORITY,
    LABEL_DISPLAY_VI,
    LABEL_NAMES,
    LABEL_TO_ID,
    MEDICAL_KEYWORDS,
    ML_FIGURE_PATHS,
    ML_RESULTS_DIR,
    MODEL_DISPLAY_NAMES,
    PREPROCESS_STATS_PATH,
    PROJECT_ROOT,
    TEST_COMPARISON_PATH,
    TEST_PATH,
    TEST_PREDICTIONS_BEST_PATH,
    TFIDF_PARAMS,
    TRAIN_PATH,
    TRANSFORMER_MODEL_DIR,
    VAL_COMPARISON_PATH,
    VAL_PATH,
    VN_ZEROSHOT_PATH,
    VN_ZEROSHOT_PREDS_PATH,
    VN_ZEROSHOT_RESULTS_PATH,
    XLMR_MODEL_NAME,
    XLMR_TRAIN_CONFIG,
    compute_ml_triage_priority,
    ensure_directories,
)
from src.model_validation import (
    checkpoint_checksums,
    finalize_prediction_artifacts,
    select_best_model,
)
from src.preprocess import clean_text_raw, clean_text_tfidf

LATENCY_BENCH_SIZE: int = 1000


def _compute_all_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    labels = list(range(len(LABEL_NAMES)))
    rec_per = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    prec_per = precision_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    f1_per = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    out: dict[str, float] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }
    for idx, name in enumerate(LABEL_NAMES):
        out[f"precision_{name}"] = float(prec_per[idx])
        out[f"recall_{name}"] = float(rec_per[idx])
        out[f"f1_{name}"] = float(f1_per[idx])
    return out


def _predict_classical(pipe: Any, texts_clean: list[str]) -> np.ndarray:
    probs = pipe.predict_proba(texts_clean)
    return np.asarray(probs, dtype=np.float64)


@torch.inference_mode()
def _predict_xlmr(
    model: Any,
    tokenizer: Any,
    texts_raw: list[str],
    device: torch.device,
    batch_size: int = 64,
    max_length: int = int(XLMR_TRAIN_CONFIG["max_length"]),
    use_bf16: bool = False,
) -> np.ndarray:
    model.eval()
    probs_chunks: list[np.ndarray] = []
    for start in range(0, len(texts_raw), batch_size):
        batch_texts = texts_raw[start : start + batch_size]
        enc = tokenizer(
            batch_texts,
            truncation=True,
            max_length=max_length,
            padding=True,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(device, non_blocking=(device.type == "cuda"))
        attention_mask = enc["attention_mask"].to(device, non_blocking=(device.type == "cuda"))
        with torch.amp.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=(use_bf16 and device.type == "cuda"),
        ):
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
        probs_chunks.append(probs)
    return np.vstack(probs_chunks).astype(np.float64)


def _benchmark_classical_cpu_1000(pipe: Any, bench_texts_clean: list[str]) -> float:
    # Warm up on 32 messages
    _ = pipe.predict_proba(bench_texts_clean[:32])
    t0 = time.perf_counter()
    _ = pipe.predict_proba(bench_texts_clean)
    elapsed = time.perf_counter() - t0
    return float(elapsed * (1000.0 / len(bench_texts_clean)))


def _benchmark_xlmr_1000(
    model: Any,
    tokenizer: Any,
    bench_texts_raw: list[str],
    device: torch.device,
    use_bf16: bool,
) -> float:
    model.to(device)
    model.eval()
    bs = 64 if device.type == "cuda" else 32
    # Warm up
    _ = _predict_xlmr(model, tokenizer, bench_texts_raw[:32], device=device, batch_size=bs, use_bf16=use_bf16)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    _ = _predict_xlmr(model, tokenizer, bench_texts_raw, device=device, batch_size=bs, use_bf16=use_bf16)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0
    return float(elapsed * (1000.0 / len(bench_texts_raw)))


def _load_all_models() -> tuple[dict[str, Any], Any, Any]:
    classical_pipes: dict[str, Any] = {}
    for m in CLASSICAL_MODEL_NAMES:
        p = CLASSICAL_MODELS_DIR / f"{m}.joblib"
        if not p.exists():
            raise FileNotFoundError(f"Missing classical model artifact: {p}")
        pipe = joblib.load(p)
        # Guarantee CPU execution for consistent CPU benchmarking
        if m == "xgboost" and hasattr(pipe.named_steps.get("clf"), "set_params"):
            pipe.named_steps["clf"].set_params(device="cpu")
        classical_pipes[m] = pipe

    if not (TRANSFORMER_MODEL_DIR / "config.json").exists():
        raise FileNotFoundError(f"Missing fine-tuned XLM-R checkpoint in {TRANSFORMER_MODEL_DIR}")
    tokenizer = AutoTokenizer.from_pretrained(TRANSFORMER_MODEL_DIR)
    xlmr_model = AutoModelForSequenceClassification.from_pretrained(
        TRANSFORMER_MODEL_DIR,
        use_kernels=False,
    )
    if hasattr(xlmr_model, "use_kernels"):
        xlmr_model.use_kernels = False
    return classical_pipes, xlmr_model, tokenizer


# ------------------------------------------------------------------------------
# Publication-quality 300 DPI ML figures (ml_01..ml_05)
# ------------------------------------------------------------------------------


def _setup_mpl_style() -> None:
    font = "Segoe UI" if "Segoe UI" in get_font_names() else "DejaVu Sans"
    plt.rcParams.update(
        {
            "font.family": font,
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.9,
            "grid.color": "#e2e8f0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
        }
    )


def _plot_ml_01_dataset_distribution() -> Path:
    stats = json.loads(PREPROCESS_STATS_PATH.read_text(encoding="utf-8"))
    train_df = pd.read_csv(TRAIN_PATH, encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=300, facecolor="white")

    # Panel A: Split distribution across 5 classes
    ax = axes[0]
    x = np.arange(len(LABEL_NAMES))
    width = 0.26
    splits = [("train", "Train (70%)", "#2563eb"), ("val", "Validation (15%)", "#f59e0b"), ("test", "Test (15%)", "#10b981")]
    for offset_idx, (sp_key, sp_lbl, color) in enumerate(splits):
        counts = [stats["distributions"][sp_key][lbl]["count"] for lbl in LABEL_NAMES]
        bars = ax.bar(x + (offset_idx - 1) * width, counts, width=width, label=sp_lbl, color=color, edgecolor="white")
        for b, c in zip(bars, counts):
            ax.text(
                b.get_x() + b.get_width() / 2,
                c + 120,
                f"{c:,}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                rotation=0 if offset_idx == 1 else 0,
                color="#1e293b",
            )

    ax.set_xticks(x)
    ax.set_xticklabels([f"{LABEL_DISPLAY_VI[l]}\n({l})" for l in LABEL_NAMES], fontsize=8.3)
    ax.set_ylabel("Số lượng tin nhắn", fontsize=9.5)
    ax.set_title("a. Phân bố 5 lớp trên tập Figure Eight sạch (N = 25.891)", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.8)
    ax.set_axisbelow(True)
    ax.set_ylim(0, max(stats["distributions"]["train"][l]["count"] for l in LABEL_NAMES) * 1.15)
    ax.legend(framealpha=0.92, fontsize=8.5)

    # Panel B: Class weights (balanced vs sqrt) & priority breakdown
    ax2 = axes[1]
    n_total = len(train_df)
    k = len(LABEL_NAMES)
    counts_tr = np.array([(train_df["label"] == l).sum() for l in LABEL_NAMES], dtype=np.float64)
    w_bal = n_total / (k * counts_tr)
    w_sqrt = np.sqrt(w_bal)

    w_bar = 0.34
    b1 = ax2.bar(x - w_bar / 2, w_bal, width=w_bar, color="#0f766e", label="Trọng số cổ điển: N / (K × N_c)")
    b2 = ax2.bar(x + w_bar / 2, w_sqrt, width=w_bar, color="#ea580c", label="Trọng số XLM-R: √(N / (K × N_c))")
    for b, v in zip(b1, w_bal):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.06, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    for b, v in zip(b2, w_sqrt):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.06, f"{v:.2f}", ha="center", va="bottom", fontsize=8)

    ax2.axhline(1.0, color="#64748b", linestyle=":", linewidth=1.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{LABEL_DISPLAY_VI[l]}\n(Bậc {LABEL_BASE_PRIORITY[l]})" for l in LABEL_NAMES], fontsize=8.3)
    ax2.set_ylabel("Hệ số trọng số lớp", fontsize=9.5)
    ax2.set_title("b. Trọng số cân bằng lớp trên tập Train (N = 18.123)", fontsize=10.5, fontweight="bold")
    ax2.grid(axis="y", alpha=0.8)
    ax2.set_axisbelow(True)
    ax2.set_ylim(0, float(w_bal.max()) * 1.18)
    ax2.legend(framealpha=0.92, fontsize=8.5)

    fig.suptitle(
        "Tổng quan bộ dữ liệu huấn luyện 5 lớp phân loại tin thiên tai (Figure Eight / Appen)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    out = ML_FIGURE_PATHS["ml_01"]
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def _plot_ml_02_model_comparison(
    val_df: pd.DataFrame, test_df: pd.DataFrame, selected_model: str
) -> Path:
    order = val_df["model"].tolist()
    val_idx = val_df.set_index("model").loc[order]
    test_idx = test_df.set_index("model").loc[order]

    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.6), dpi=300, facecolor="white")

    # Panel A: F1-macro (Val vs Test) + Recall(help_shelter) + CV std error bars for classical only
    ax = axes[0]
    y_pos = np.arange(len(order))
    h = 0.25

    val_f1 = val_idx["f1_macro"].to_numpy()
    test_f1 = test_idx["f1_macro"].to_numpy()
    test_rec_hs = test_idx["recall_help_shelter"].to_numpy()
    cv_mean = val_idx["cv_f1_macro_mean"].to_numpy()
    cv_std = val_idx["cv_f1_macro_std"].to_numpy()

    b_val = ax.barh(y_pos - h, val_f1, height=h, color="#2563eb", label="Validation F1-macro (khóa chọn)")
    b_tst = ax.barh(y_pos, test_f1, height=h, color="#0f766e", label="Test F1-macro (đánh giá cuối)")
    b_hs = ax.barh(y_pos + h, test_rec_hs, height=h, color="#dc2626", alpha=0.85, label="Test Recall (help_shelter)")

    # Plot 5-fold CV mean ± std marker ONLY for classical models that ran CV
    has_cv = np.isfinite(cv_mean) & np.isfinite(cv_std)
    if has_cv.any():
        ax.errorbar(
            cv_mean[has_cv],
            y_pos[has_cv] - h,
            xerr=cv_std[has_cv],
            fmt="o",
            color="#0f172a",
            ecolor="#0f172a",
            elinewidth=1.4,
            capsize=3.5,
            markersize=4.5,
            zorder=5,
            label="5-fold CV F1-macro ± std (chỉ mô hình cổ điển)",
        )

    for idx_bar, bar in enumerate(b_val):
        w = bar.get_width()
        x_txt = w + 0.010
        if has_cv[idx_bar]:
            x_txt = max(w, float(cv_mean[idx_bar] + cv_std[idx_bar])) + 0.014
        ax.text(x_txt, bar.get_y() + bar.get_height() / 2, f"{w:.3f}", va="center", fontsize=7.6)
    for bars in (b_tst, b_hs):
        for bar in bars:
            w = bar.get_width()
            ax.text(w + 0.010, bar.get_y() + bar.get_height() / 2, f"{w:.3f}", va="center", fontsize=7.6)

    ylabels = [
        f"[KHÓA] {MODEL_DISPLAY_NAMES[m]}" if m == selected_model else MODEL_DISPLAY_NAMES[m]
        for m in order
    ]
    ax.set_yticks(y_pos)
    ax.set_yticklabels(ylabels, fontsize=8.8)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 0.92)
    ax.set_xlabel("Điểm số (0–1)", fontsize=9.5)
    ax.set_title("a. So sánh F1-macro & Recall lớp khẩn (Val / Test / 5-fold CV)", fontsize=10.3, fontweight="bold")
    ax.grid(axis="x", alpha=0.8)
    ax.set_axisbelow(True)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.48, -0.15),
        ncol=2,
        fontsize=7.8,
        framealpha=0.95,
    )

    # Panel B: Inference latency for 1,000 messages (CPU log-scale + GPU for XLM-R)
    ax2 = axes[1]
    cpu_lat = val_idx["cpu_latency_sec_per_1000"].to_numpy()
    gpu_lat = val_idx["gpu_latency_sec_per_1000"].to_numpy()

    bars_cpu = ax2.barh(y_pos - 0.14, cpu_lat, height=0.28, color="#475569", label="CPU (giây / 1.000 tin)")
    for bar, v in zip(bars_cpu, cpu_lat):
        ax2.text(v * 1.12, bar.get_y() + bar.get_height() / 2, f"{v:.3f}s", va="center", fontsize=8.0)

    has_gpu = np.isfinite(gpu_lat)
    if has_gpu.any():
        bars_gpu = ax2.barh(
            y_pos[has_gpu] + 0.14,
            gpu_lat[has_gpu],
            height=0.28,
            color="#f59e0b",
            label="GPU RTX 5050 bf16 (giây / 1.000 tin)",
        )
        for bar, v in zip(bars_gpu, gpu_lat[has_gpu]):
            ax2.text(v * 1.12, bar.get_y() + bar.get_height() / 2, f"{v:.3f}s", va="center", fontsize=8.0, color="#b45309")

    ax2.set_xscale("log")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(ylabels, fontsize=8.8)
    ax2.invert_yaxis()
    ax2.set_xlim(left=min(float(cpu_lat.min()) * 0.5, 0.01), right=float(cpu_lat.max()) * 3.5)
    ax2.set_xlabel("Thời gian xử lý 1.000 tin (giây, thang log)", fontsize=9.5)
    ax2.set_title("b. Độ trễ suy luận 1.000 tin nhắn (CPU & GPU)", fontsize=10.3, fontweight="bold")
    ax2.grid(axis="x", which="both", alpha=0.7)
    ax2.set_axisbelow(True)
    ax2.legend(loc="lower right", fontsize=8.0, framealpha=0.93)

    fig.suptitle(
        f"Đối chiếu 5 mô hình phân loại (Mô hình khóa trên Validation: {MODEL_DISPLAY_NAMES[selected_model]})",
        fontsize=11.8,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0.0, 0.06, 1.0, 0.94])
    out = ML_FIGURE_PATHS["ml_02"]
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def _plot_ml_03_confusion_matrix_best(
    test_preds_df: pd.DataFrame, selected_model: str
) -> Path:
    y_true = test_preds_df["true_label_id"].to_numpy(dtype=int)
    y_pred = test_preds_df["pred_label_id"].to_numpy(dtype=int)
    labels = list(range(len(LABEL_NAMES)))

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_norm = cm.astype(np.float64) / np.maximum(1, cm.sum(axis=1, keepdims=True))

    prec = precision_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    rec = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    f1 = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.7), dpi=300, facecolor="white")

    # Panel A: Normalized confusion matrix with raw counts
    ax = axes[0]
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    short_labels = [LABEL_DISPLAY_VI[l] for l in LABEL_NAMES]
    ax.set_xticks(range(len(LABEL_NAMES)))
    ax.set_yticks(range(len(LABEL_NAMES)))
    ax.set_xticklabels(short_labels, rotation=24, ha="right", fontsize=8.4)
    ax.set_yticklabels(short_labels, fontsize=8.4)
    ax.set_xlabel("Nhãn dự đoán (Predicted)", fontsize=9.5)
    ax.set_ylabel("Nhãn tham chiếu (True)", fontsize=9.5)
    ax.set_title("a. Ma trận nhầm lẫn trên tập Test (N = 3.884)", fontsize=10.5, fontweight="bold")

    for i in range(len(LABEL_NAMES)):
        for j in range(len(LABEL_NAMES)):
            pct = 100.0 * cm_norm[i, j]
            cnt = cm[i, j]
            txt_color = "white" if cm_norm[i, j] > 0.55 else "#0f172a"
            ax.text(j, i, f"{cnt}\n({pct:.1f}%)", ha="center", va="center", color=txt_color, fontsize=8.0, fontweight="bold" if i == j else "normal")

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Tỷ lệ theo hàng (Recall)")

    # Panel B: Per-class Precision / Recall / F1
    ax2 = axes[1]
    x = np.arange(len(LABEL_NAMES))
    w = 0.26
    b1 = ax2.bar(x - w, prec, width=w, color="#2563eb", label="Precision")
    b2 = ax2.bar(x, rec, width=w, color="#dc2626", label="Recall")
    b3 = ax2.bar(x + w, f1, width=w, color="#0f766e", label="F1-score")
    for bars in (b1, b2, b3):
        for b in bars:
            v = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=7.6)

    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{LABEL_DISPLAY_VI[l]}\n(n={int(cm[i].sum())})" for i, l in enumerate(LABEL_NAMES)], fontsize=8.2)
    ax2.set_ylim(0.0, 1.08)
    ax2.set_ylabel("Điểm số (0–1)", fontsize=9.5)
    ax2.set_title("b. Chỉ số Precision / Recall / F1 theo từng lớp (Test)", fontsize=10.5, fontweight="bold")
    ax2.grid(axis="y", alpha=0.8)
    ax2.set_axisbelow(True)
    ax2.legend(framealpha=0.92, fontsize=8.5)

    macro_f1 = f1_score(y_true, y_pred, average="macro")
    acc = accuracy_score(y_true, y_pred)
    fig.suptitle(
        f"Chi tiết hiệu năng mô hình khóa: {MODEL_DISPLAY_NAMES[selected_model]} "
        f"(Test Acc = {acc:.4f} · F1-macro = {macro_f1:.4f})",
        fontsize=11.6,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    out = ML_FIGURE_PATHS["ml_03"]
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def _plot_ml_04_confidence_and_triage(
    test_preds_df: pd.DataFrame, selected_model: str
) -> Path:
    correct = test_preds_df["true_label"] == test_preds_df["pred_label"]
    conf = test_preds_df["confidence"].to_numpy(dtype=np.float64)

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.5), dpi=300, facecolor="white")

    # Panel A: Confidence distribution (Correct vs Misclassified)
    ax = axes[0]
    bins = np.linspace(0.2, 1.0, 17)
    ax.hist(
        conf[correct],
        bins=bins,
        alpha=0.75,
        color="#0f766e",
        edgecolor="white",
        label=f"Dự đoán đúng (n={int(correct.sum()):,})",
    )
    ax.hist(
        conf[~correct],
        bins=bins,
        alpha=0.75,
        color="#dc2626",
        edgecolor="white",
        label=f"Dự đoán sai (n={int((~correct).sum()):,})",
    )
    ax.axvline(float(np.median(conf[correct])), color="#065f46", linestyle="--", lw=1.4, label=f"Trung vị đúng ({np.median(conf[correct]):.2f})")
    ax.axvline(float(np.median(conf[~correct])), color="#991b1b", linestyle="--", lw=1.4, label=f"Trung vị sai ({np.median(conf[~correct]):.2f})")
    ax.set_xlabel("Điểm tin cậy dự đoán (max probability)", fontsize=9.5)
    ax.set_ylabel("Số lượng tin nhắn", fontsize=9.5)
    ax.set_title("a. Phân bố độ tin cậy dự đoán (Đúng vs Sai trên Test)", fontsize=10.3, fontweight="bold")
    ax.grid(axis="y", alpha=0.8)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8.0, framealpha=0.92)

    # Panel B: Reliability diagram + Triage tier count comparison
    ax2 = axes[1]
    edges = np.linspace(0.2, 1.0, 9)
    bin_centers = []
    bin_accs = []
    bin_counts = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf >= lo) & (conf < hi if hi < 1.0 else conf <= hi)
        if mask.sum() > 0:
            bin_centers.append(float(conf[mask].mean()))
            bin_accs.append(float(correct[mask].mean()))
            bin_counts.append(int(mask.sum()))

    ax2.plot([0.2, 1.0], [0.2, 1.0], linestyle="--", color="#64748b", lw=1.2, label="Hiệu chỉnh lý tưởng (y = x)")
    ax2.plot(bin_centers, bin_accs, marker="o", color="#2563eb", lw=2.0, markersize=6.5, label="Độ chính xác thực nghiệm (Test)")
    for cx, cy, n in zip(bin_centers, bin_accs, bin_counts):
        ax2.annotate(f"n={n}", xy=(cx, cy), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=7.6, color="#1e293b")

    # Add inset text box summarizing triage tier comparison (True vs ML Pred)
    t_true = test_preds_df["true_priority"].value_counts().to_dict()
    t_pred = test_preds_df["pred_priority"].value_counts().to_dict()
    med_esc = int(((test_preds_df["pred_label"] == "deliver_supply") & (test_preds_df["pred_priority"] == 3)).sum())
    box_txt = (
        "Phân bố bậc ưu tiên (Test, N=3.884):\n"
        f"  Bậc 3 (Khẩn): Thực={t_true.get(3, 0):,} | ML={t_pred.get(3, 0):,} (nâng y tế={med_esc})\n"
        f"  Bậc 2 (Đường/TT): Thực={t_true.get(2, 0):,} | ML={t_pred.get(2, 0):,}\n"
        f"  Bậc 1 (Cảnh báo): Thực={t_true.get(1, 0):,} | ML={t_pred.get(1, 0):,}\n"
        f"  Bậc 0 (Loại): Thực={t_true.get(0, 0):,} | ML={t_pred.get(0, 0):,}"
    )
    ax2.text(
        0.03,
        0.96,
        box_txt,
        transform=ax2.transAxes,
        va="top",
        fontsize=7.6,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1", "alpha": 0.94},
    )

    ax2.set_xlim(0.2, 1.03)
    ax2.set_ylim(0.0, 1.05)
    ax2.set_xlabel("Điểm tin cậy trung bình trong khoảng", fontsize=9.5)
    ax2.set_ylabel("Tỷ lệ phân loại đúng thực nghiệm", fontsize=9.5)
    ax2.set_title("b. Độ hiệu chỉnh điểm tin cậy & phân tầng ưu tiên", fontsize=10.3, fontweight="bold")
    ax2.grid(alpha=0.8)
    ax2.legend(loc="lower right", fontsize=8.0, framealpha=0.92)

    fig.suptitle(
        f"Đánh giá điểm tin cậy & quy tắc xếp bậc ưu tiên — {MODEL_DISPLAY_NAMES[selected_model]}",
        fontsize=11.6,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.01,
        "Lưu ý: Điểm tin cậy dùng để xếp thứ tự xử lý trong cùng bậc ưu tiên trên dữ liệu Figure Eight, không phải xác suất xảy ra sự cố thực tế tại Huế.",
        ha="center",
        fontsize=8.2,
        color="#475569",
    )
    fig.tight_layout(rect=[0.0, 0.035, 1.0, 0.94])
    out = ML_FIGURE_PATHS["ml_04"]
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def _plot_ml_05_vn_zeroshot(
    vn_results_df: pd.DataFrame,
    vn_preds_df: pd.DataFrame,
) -> Path:
    xlmr_preds = vn_preds_df[vn_preds_df["model"] == "xlm_roberta"].copy()
    y_true = xlmr_preds["true_label_id"].to_numpy(dtype=int)
    y_pred = xlmr_preds["pred_label_id"].to_numpy(dtype=int)
    labels = list(range(len(LABEL_NAMES)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.7), dpi=300, facecolor="white")

    # Panel A: Confusion matrix for XLM-R zero-shot on 50 Hue Vietnamese sentences
    ax = axes[0]
    im = ax.imshow(cm, cmap="Oranges", vmin=0, vmax=10)
    short_labels = [LABEL_DISPLAY_VI[l] for l in LABEL_NAMES]
    ax.set_xticks(range(len(LABEL_NAMES)))
    ax.set_yticks(range(len(LABEL_NAMES)))
    ax.set_xticklabels(short_labels, rotation=24, ha="right", fontsize=8.4)
    ax.set_yticklabels(short_labels, fontsize=8.4)
    ax.set_xlabel("Nhãn dự đoán XLM-R (Zero-shot EN → VI)", fontsize=9.5)
    ax.set_ylabel("Nhãn tham chiếu (50 câu Huế)", fontsize=9.5)
    xlmr_row = vn_results_df[vn_results_df["model"] == "xlm_roberta"].iloc[0]
    ax.set_title(
        f"a. Ma trận nhầm lẫn XLM-R trên 50 câu Huế "
        f"(Acc={xlmr_row['accuracy']:.2f}, F1-macro={xlmr_row['f1_macro']:.2f})",
        fontsize=10.1,
        fontweight="bold",
    )
    for i in range(len(LABEL_NAMES)):
        for j in range(len(LABEL_NAMES)):
            txt_color = "white" if cm[i, j] >= 6 else "#0f172a"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=txt_color, fontsize=9.5, fontweight="bold" if i == j else "normal")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Số câu (mỗi lớp 10 câu)")

    # Panel B: Per-class Recall / F1 (and comparison with locked model if different)
    ax2 = axes[1]
    x = np.arange(len(LABEL_NAMES))
    evaluated_models = vn_results_df["model"].tolist()

    if len(evaluated_models) == 1:
        rec = [float(xlmr_row[f"recall_{l}"]) for l in LABEL_NAMES]
        f1 = [float(xlmr_row[f"f1_{l}"]) for l in LABEL_NAMES]
        w = 0.34
        b1 = ax2.bar(x - w / 2, rec, width=w, color="#ea580c", label="XLM-R Zero-shot Recall")
        b2 = ax2.bar(x + w / 2, f1, width=w, color="#0f766e", label="XLM-R Zero-shot F1-score")
        for bars in (b1, b2):
            for b in bars:
                v = b.get_height()
                ax2.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=8.0)
    else:
        w = 0.34
        colors = ["#ea580c", "#2563eb"]
        for m_idx, m_key in enumerate(evaluated_models[:2]):
            row_m = vn_results_df[vn_results_df["model"] == m_key].iloc[0]
            f1_m = [float(row_m[f"f1_{l}"]) for l in LABEL_NAMES]
            bars = ax2.bar(
                x + (m_idx - 0.5) * w,
                f1_m,
                width=w,
                color=colors[m_idx],
                label=f"{MODEL_DISPLAY_NAMES[m_key]} (F1={row_m['f1_macro']:.2f})",
            )
            for b in bars:
                v = b.get_height()
                ax2.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=8.0)

    # Annotate well-meaning comments vs everyday noise in irrelevant (10 sentences)
    irr_rows = xlmr_preds[xlmr_preds["true_label"] == "irrelevant"]
    wm = irr_rows[irr_rows["note"].str.contains("thiện chí", case=False, na=False)]
    ed = irr_rows[~irr_rows["note"].str.contains("thiện chí", case=False, na=False)]
    wm_ok = int((wm["pred_label"] == "irrelevant").sum())
    ed_ok = int((ed["pred_label"] == "irrelevant").sum())
    note_txt = (
        f"Phân tách 10 câu 'irrelevant' (XLM-R):\n"
        f"  • Bình luận thiện chí (đẩy bài/cầu an): đúng {wm_ok}/{len(wm)}\n"
        f"  • Tin đời thường không liên quan: đúng {ed_ok}/{len(ed)}\n"
        "• Bộ 50 câu Huế chỉ dùng kiểm thử phụ,\n"
        "  tách biệt hoàn toàn khỏi train và chọn mô hình."
    )
    ax2.text(
        0.02,
        0.97,
        note_txt,
        transform=ax2.transAxes,
        va="top",
        fontsize=7.7,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#fffbeb", "edgecolor": "#fcd34d", "alpha": 0.94},
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels([LABEL_DISPLAY_VI[l] for l in LABEL_NAMES], rotation=18, ha="right", fontsize=8.4)
    ax2.set_ylim(0.0, 1.42)
    ax2.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax2.set_ylabel("Điểm số (0–1)", fontsize=9.5)
    ax2.set_title("b. Hiệu năng theo lớp & phân tích bình luận thiện chí", fontsize=10.1, fontweight="bold")
    ax2.grid(axis="y", alpha=0.8)
    ax2.set_axisbelow(True)
    ax2.legend(loc="upper right", fontsize=8.0, framealpha=0.94)

    fig.suptitle(
        "Kiểm thử bổ sung Zero-shot tiếng Việt trên 50 tin giả lập bối cảnh lũ TP. Huế",
        fontsize=11.6,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.01,
        "Giới hạn chuyển ngôn ngữ: Mô hình huấn luyện trên tiếng Anh (Figure Eight); từ vựng TF-IDF không chuyển ngôn ngữ, XLM-R chuyển giao zero-shot chưa tinh chỉnh từ lóng/địa danh Huế.",
        ha="center",
        fontsize=8.0,
        color="#475569",
    )
    fig.tight_layout(rect=[0.0, 0.035, 1.0, 0.94])
    out = ML_FIGURE_PATHS["ml_05"]
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


# ------------------------------------------------------------------------------
# Main evaluation pipeline
# ------------------------------------------------------------------------------


def evaluate_all_models() -> dict[str, Any]:
    """Execute Stage A (Val + Lock) -> Stage B (Test) -> Stage C (VN Hue) -> Stage D (ml_01..ml_05)."""
    ensure_directories()
    _setup_mpl_style()

    classical_pipes, xlmr_model, tokenizer = _load_all_models()
    cv_df = pd.read_csv(CV_RESULTS_PATH, encoding="utf-8").set_index("model")

    gpu_available = torch.cuda.is_available()
    gpu_device = torch.device("cuda") if gpu_available else torch.device("cpu")
    cpu_device = torch.device("cpu")
    use_bf16 = bool(XLMR_TRAIN_CONFIG["bf16"] and gpu_available and torch.cuda.is_bf16_supported())

    # ==========================================================================
    # STAGE A: VALIDATION COMPARISON & MODEL LOCKING (test.csv NOT OPENED YET)
    # ==========================================================================
    print("=== STAGE A: VALIDATION COMPARISON & LOCKING (val.csv ONLY) ===")
    val_df = pd.read_csv(VAL_PATH, encoding="utf-8")
    X_val_clean = val_df["text_clean"].astype(str).tolist()
    X_val_raw = val_df["text_raw"].astype(str).tolist()
    y_val = val_df["label_id"].to_numpy(dtype=int)

    bench_clean = X_val_clean[:LATENCY_BENCH_SIZE]
    bench_raw = X_val_raw[:LATENCY_BENCH_SIZE]

    val_rows: list[dict[str, Any]] = []
    latencies_cpu: dict[str, float] = {}
    latencies_gpu: dict[str, float] = {}

    for m in ALL_MODEL_NAMES:
        if m == "xlm_roberta":
            cpu_lat = _benchmark_xlmr_1000(xlmr_model, tokenizer, bench_raw, device=cpu_device, use_bf16=False)
            gpu_lat = (
                _benchmark_xlmr_1000(xlmr_model, tokenizer, bench_raw, device=gpu_device, use_bf16=use_bf16)
                if gpu_available
                else float("nan")
            )
            eval_dev = gpu_device if gpu_available else cpu_device
            xlmr_model.to(eval_dev)
            probs = _predict_xlmr(
                xlmr_model, tokenizer, X_val_raw, device=eval_dev, batch_size=64, use_bf16=use_bf16
            )
            cv_f1_m, cv_f1_s = float("nan"), float("nan")
            cv_acc_m, cv_acc_s = float("nan"), float("nan")
            cv_rec_hs_m, cv_rec_hs_s = float("nan"), float("nan")
            ran_cv = False
        else:
            pipe = classical_pipes[m]
            cpu_lat = _benchmark_classical_cpu_1000(pipe, bench_clean)
            gpu_lat = float("nan")
            probs = _predict_classical(pipe, X_val_clean)
            cv_row = cv_df.loc[m]
            cv_f1_m = float(cv_row["f1_macro_mean"])
            cv_f1_s = float(cv_row["f1_macro_std"])
            cv_acc_m = float(cv_row["accuracy_mean"])
            cv_acc_s = float(cv_row["accuracy_std"])
            cv_rec_hs_m = float(cv_row["recall_help_shelter_mean"])
            cv_rec_hs_s = float(cv_row["recall_help_shelter_std"])
            ran_cv = True

        latencies_cpu[m] = cpu_lat
        latencies_gpu[m] = gpu_lat

        y_pred = np.argmax(probs, axis=1)
        metrics = _compute_all_metrics(y_val, y_pred)
        row = {
            "model": m,
            "display_name": MODEL_DISPLAY_NAMES[m],
            "ran_5fold_cv": ran_cv,
            "cv_f1_macro_mean": round(cv_f1_m, 6) if np.isfinite(cv_f1_m) else np.nan,
            "cv_f1_macro_std": round(cv_f1_s, 6) if np.isfinite(cv_f1_s) else np.nan,
            "cv_accuracy_mean": round(cv_acc_m, 6) if np.isfinite(cv_acc_m) else np.nan,
            "cv_accuracy_std": round(cv_acc_s, 6) if np.isfinite(cv_acc_s) else np.nan,
            "cv_recall_help_shelter_mean": round(cv_rec_hs_m, 6) if np.isfinite(cv_rec_hs_m) else np.nan,
            "cv_recall_help_shelter_std": round(cv_rec_hs_s, 6) if np.isfinite(cv_rec_hs_s) else np.nan,
            **{k: round(v, 6) for k, v in metrics.items()},
            "cpu_latency_sec_per_1000": round(cpu_lat, 4),
            "gpu_latency_sec_per_1000": round(gpu_lat, 4) if np.isfinite(gpu_lat) else np.nan,
        }
        val_rows.append(row)
        print(
            f"  [VAL] {m:<14s} | F1-macro={metrics['f1_macro']:.4f} | Acc={metrics['accuracy']:.4f} | "
            f"Recall(help_shelter)={metrics['recall_help_shelter']:.4f} | "
            f"CPU={cpu_lat:.3f}s/1k" + (f" | GPU={gpu_lat:.3f}s/1k" if np.isfinite(gpu_lat) else "")
        )

    val_comp_df = pd.DataFrame(val_rows)
    selection = select_best_model(val_comp_df)
    val_comp_df = (
        val_comp_df.set_index("model").loc[selection["ranking_order"]].reset_index()
    )
    val_comp_df.to_csv(VAL_COMPARISON_PATH, index=False, encoding="utf-8", lineterminator="\n")

    selected_model = selection["selected_model"]
    selected_row_val = val_comp_df.iloc[0].to_dict()
    model_path = (
        TRANSFORMER_MODEL_DIR if selected_model == "xlm_roberta"
        else CLASSICAL_MODELS_DIR / f"{selected_model}.joblib"
    )

    locked_meta: dict[str, Any] = {
        "locked_at_utc": datetime.now(timezone.utc).isoformat(),
        "locked_before_test": True,
        "selection_split": "val.csv",
        "selection_criterion": "highest val f1_macro -> highest val recall_help_shelter -> lowest cpu_latency_sec_per_1000",
        "selected_model": selected_model,
        "display_name": selection["display_name"],
        "model_type": selection["model_type"],
        "model_path": model_path.relative_to(PROJECT_ROOT).as_posix(),
        "checkpoint_sha256": checkpoint_checksums(model_path),
        "checksum_origin": "checkpoint_before_test_predictions_after_export",
        "input_text_column": selection["input_text_column"],
        "val_ranking_order": selection["ranking_order"],
        "val_metrics": {
            "accuracy": float(selected_row_val["accuracy"]),
            "precision_macro": float(selected_row_val["precision_macro"]),
            "recall_macro": float(selected_row_val["recall_macro"]),
            "f1_macro": float(selected_row_val["f1_macro"]),
            "f1_weighted": float(selected_row_val["f1_weighted"]),
            "recall_help_shelter": float(selected_row_val["recall_help_shelter"]),
            "cpu_latency_sec_per_1000": float(selected_row_val["cpu_latency_sec_per_1000"]),
            "gpu_latency_sec_per_1000": (
                None
                if pd.isna(selected_row_val["gpu_latency_sec_per_1000"])
                else float(selected_row_val["gpu_latency_sec_per_1000"])
            ),
        },
        "locked_preprocessing": {
            "classical": "clean_text_tfidf (lowercase ASCII letters + TfidfVectorizer)",
            "tfidf_params": TFIDF_PARAMS,
            "transformer": f"clean_text_raw (preserve casing/punctuation) + {XLMR_MODEL_NAME} tokenizer (max_length={XLMR_TRAIN_CONFIG['max_length']})",
        },
        "locked_triage_rules": {
            "label_base_priority": LABEL_BASE_PRIORITY,
            "medical_escalation_label": "deliver_supply",
            "medical_escalation_priority": 3,
            "medical_keywords_en": list(MEDICAL_KEYWORDS),
            "decision_threshold": "argmax over 5-class probabilities (no post-hoc threshold tuning on test)",
        },
        "confidence_interpretation_note": (
            "Điểm confidence là xác suất dự đoán cao nhất (max probability) từ mô hình huấn luyện trên Figure Eight; "
            "chỉ dùng để xếp thứ tự ưu tiên trong cùng bậc điều phối, không phải xác suất xảy ra sự cố thực tế tại TP. Huế."
        ),
        "cross_lingual_limitation_note": (
            "Các mô hình huấn luyện trên dữ liệu tiếng Anh (Figure Eight). Mô hình TF-IDF không chuyển ngôn ngữ sang tiếng Việt; "
            "XLM-RoBERTa hỗ trợ chuyển giao đa ngôn ngữ zero-shot nhưng chưa được tinh chỉnh trên nhật ký lũ tiếng Việt/Hue-S "
            "và địa danh đặc thù Huế. Bộ 50 câu tiếng Việt Huế chỉ dùng kiểm thử bổ sung."
        ),
    }
    BEST_MODEL_META_PATH.write_text(
        json.dumps(locked_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"\n  >>> LOCKED BEST MODEL ON VAL: {selected_model} "
        f"(Val F1-macro={locked_meta['val_metrics']['f1_macro']:.4f}) -> {BEST_MODEL_META_PATH}"
    )

    # ==========================================================================
    # STAGE B: FINAL LOCKED TEST EVALUATION (test.csv, N = 3,884)
    # ==========================================================================
    print("\n=== STAGE B: FINAL LOCKED EVALUATION ON test.csv ===")
    test_df = pd.read_csv(TEST_PATH, encoding="utf-8")
    X_test_clean = test_df["text_clean"].astype(str).tolist()
    X_test_raw = test_df["text_raw"].astype(str).tolist()
    y_test = test_df["label_id"].to_numpy(dtype=int)

    test_rows: list[dict[str, Any]] = []
    cm_dict: dict[str, list[list[int]]] = {}
    reports_dict: dict[str, Any] = {}
    best_test_probs: np.ndarray | None = None

    for m in selection["ranking_order"]:
        if m == "xlm_roberta":
            eval_dev = gpu_device if gpu_available else cpu_device
            xlmr_model.to(eval_dev)
            probs = _predict_xlmr(
                xlmr_model, tokenizer, X_test_raw, device=eval_dev, batch_size=64, use_bf16=use_bf16
            )
            ran_cv = False
            cv_f1_m, cv_f1_s = np.nan, np.nan
        else:
            probs = _predict_classical(classical_pipes[m], X_test_clean)
            ran_cv = True
            cv_f1_m = float(cv_df.loc[m, "f1_macro_mean"])
            cv_f1_s = float(cv_df.loc[m, "f1_macro_std"])

        if m == selected_model:
            best_test_probs = probs.copy()

        y_pred = np.argmax(probs, axis=1)
        metrics = _compute_all_metrics(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred, labels=list(range(len(LABEL_NAMES))))
        cm_dict[m] = cm.tolist()
        reports_dict[m] = classification_report(
            y_test,
            y_pred,
            labels=list(range(len(LABEL_NAMES))),
            target_names=LABEL_NAMES,
            output_dict=True,
            zero_division=0,
        )

        row = {
            "model": m,
            "display_name": MODEL_DISPLAY_NAMES[m],
            "is_locked_best": (m == selected_model),
            "ran_5fold_cv": ran_cv,
            "cv_f1_macro_mean": round(cv_f1_m, 6) if np.isfinite(cv_f1_m) else np.nan,
            "cv_f1_macro_std": round(cv_f1_s, 6) if np.isfinite(cv_f1_s) else np.nan,
            **{k: round(v, 6) for k, v in metrics.items()},
            "cpu_latency_sec_per_1000": round(latencies_cpu[m], 4),
            "gpu_latency_sec_per_1000": round(latencies_gpu[m], 4) if np.isfinite(latencies_gpu[m]) else np.nan,
        }
        test_rows.append(row)
        print(
            f"  [TEST] {m:<14s} | F1-macro={metrics['f1_macro']:.4f} | "
            f"F1-weighted={metrics['f1_weighted']:.4f} | Acc={metrics['accuracy']:.4f} | "
            f"Recall(help_shelter)={metrics['recall_help_shelter']:.4f}"
        )

    test_comp_df = pd.DataFrame(test_rows)
    test_comp_df.to_csv(TEST_COMPARISON_PATH, index=False, encoding="utf-8", lineterminator="\n")

    (ML_RESULTS_DIR / "confusion_matrices_test.json").write_text(
        json.dumps({"labels": LABEL_NAMES, "confusion_matrices": cm_dict}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (ML_RESULTS_DIR / "classification_reports_test.json").write_text(
        json.dumps(reports_dict, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    # Export data/processed/test_predictions_best.csv for Phase 2.2 event generation
    assert best_test_probs is not None
    pred_ids = np.argmax(best_test_probs, axis=1).astype(int)
    pred_labels = [ID_TO_LABEL[i] for i in pred_ids]
    pred_priorities = [
        compute_ml_triage_priority(lbl, txt)
        for lbl, txt in zip(pred_labels, test_df["text_raw"].astype(str).tolist())
    ]

    best_preds_df = pd.DataFrame(
        {
            "id": test_df["id"].to_numpy(),
            "genre": test_df["genre"].to_numpy(),
            "text_raw": test_df["text_raw"].to_numpy(),
            "true_label": test_df["label"].to_numpy(),
            "true_label_id": test_df["label_id"].to_numpy(),
            "true_priority": test_df["priority"].to_numpy(),
            "medical_help": test_df["medical_help"].to_numpy(),
            "pred_label": pred_labels,
            "pred_label_id": pred_ids,
            "pred_priority": pred_priorities,
            "confidence": np.round(np.max(best_test_probs, axis=1), 6),
        }
    )
    for idx, name in enumerate(LABEL_NAMES):
        best_preds_df[f"prob_{name}"] = np.round(best_test_probs[:, idx], 6)
    best_preds_df.to_csv(TEST_PREDICTIONS_BEST_PATH, index=False, encoding="utf-8", lineterminator="\n")
    finalize_prediction_artifacts(locked_meta)
    print(f"  Saved locked best predictions ({len(best_preds_df):,} rows) -> {TEST_PREDICTIONS_BEST_PATH}")

    # ==========================================================================
    # STAGE C: AUXILIARY 50-SENTENCE VIETNAMESE HUE ZERO-SHOT EVALUATION
    # ==========================================================================
    print("\n=== STAGE C: AUXILIARY 50-SENTENCE HUE VIETNAMESE ZERO-SHOT TEST ===")
    vn_df = pd.read_csv(VN_ZEROSHOT_PATH, encoding="utf-8")
    vn_raw = [clean_text_raw(t) for t in vn_df["text_raw"].astype(str).tolist()]
    vn_clean = [clean_text_tfidf(t) for t in vn_raw]
    y_vn = vn_df["true_label"].map(LABEL_TO_ID).to_numpy(dtype=int)

    vn_models_to_eval = ["xlm_roberta"]
    if selected_model != "xlm_roberta":
        vn_models_to_eval.append(selected_model)

    vn_summary_rows: list[dict[str, Any]] = []
    vn_pred_frames: list[pd.DataFrame] = []
    vn_cm_dict: dict[str, list[list[int]]] = {}

    for m in vn_models_to_eval:
        if m == "xlm_roberta":
            eval_dev = gpu_device if gpu_available else cpu_device
            xlmr_model.to(eval_dev)
            probs = _predict_xlmr(
                xlmr_model, tokenizer, vn_raw, device=eval_dev, batch_size=32, use_bf16=use_bf16
            )
            transfer_note = (
                "Zero-shot EN->VI bằng biểu diễn đa ngôn ngữ XLM-R; chưa fine-tune tiếng Việt/Hue-S, "
                "có thể nhầm từ lóng đẩy bài và địa danh Huế."
            )
        else:
            probs = _predict_classical(classical_pipes[m], vn_clean)
            transfer_note = (
                "TF-IDF từ vựng tiếng Anh không có giao thoa từ vựng với tiếng Việt; "
                "chỉ đánh giá để minh họa giới hạn chuyển ngôn ngữ."
            )

        p_ids = np.argmax(probs, axis=1).astype(int)
        p_labels = [ID_TO_LABEL[i] for i in p_ids]
        metrics = _compute_all_metrics(y_vn, p_ids)
        cm_vn = confusion_matrix(y_vn, p_ids, labels=list(range(len(LABEL_NAMES))))
        vn_cm_dict[m] = cm_vn.tolist()

        # Breakdown on well-meaning vs everyday irrelevant sentences
        wm_mask = (vn_df["true_label"] == "irrelevant") & vn_df["note"].str.contains("thiện chí", case=False, na=False)
        ed_mask = (vn_df["true_label"] == "irrelevant") & (~wm_mask)
        wm_acc = float((np.array(p_labels)[wm_mask.to_numpy()] == "irrelevant").mean()) if wm_mask.any() else np.nan
        ed_acc = float((np.array(p_labels)[ed_mask.to_numpy()] == "irrelevant").mean()) if ed_mask.any() else np.nan

        vn_summary_rows.append(
            {
                "model": m,
                "display_name": MODEL_DISPLAY_NAMES[m],
                "is_locked_best": (m == selected_model),
                "n_samples": int(len(vn_df)),
                **{k: round(v, 6) for k, v in metrics.items()},
                "well_meaning_irrelevant_acc": round(wm_acc, 4),
                "everyday_irrelevant_acc": round(ed_acc, 4),
                "language_transfer_note": transfer_note,
            }
        )

        pf = pd.DataFrame(
            {
                "model": m,
                "id": vn_df["id"].to_numpy(),
                "text_raw": vn_df["text_raw"].to_numpy(),
                "note": vn_df["note"].to_numpy(),
                "true_label": vn_df["true_label"].to_numpy(),
                "true_label_id": y_vn,
                "true_priority": vn_df["true_priority"].to_numpy(),
                "pred_label": p_labels,
                "pred_label_id": p_ids,
                "confidence": np.round(np.max(probs, axis=1), 6),
                "correct": (p_ids == y_vn).astype(int),
            }
        )
        for idx, name in enumerate(LABEL_NAMES):
            pf[f"prob_{name}"] = np.round(probs[:, idx], 6)
        vn_pred_frames.append(pf)

        print(
            f"  [VN-50] {m:<14s} | Acc={metrics['accuracy']:.4f} | F1-macro={metrics['f1_macro']:.4f} | "
            f"Recall(help_shelter)={metrics['recall_help_shelter']:.4f} | "
            f"Well-meaning irr acc={wm_acc:.2f} | Everyday irr acc={ed_acc:.2f}"
        )

    vn_results_df = pd.DataFrame(vn_summary_rows)
    vn_results_df.to_csv(VN_ZEROSHOT_RESULTS_PATH, index=False, encoding="utf-8", lineterminator="\n")
    vn_preds_all = pd.concat(vn_pred_frames, ignore_index=True)
    vn_preds_all.to_csv(VN_ZEROSHOT_PREDS_PATH, index=False, encoding="utf-8", lineterminator="\n")
    (ML_RESULTS_DIR / "confusion_matrices_vn50.json").write_text(
        json.dumps({"labels": LABEL_NAMES, "confusion_matrices": vn_cm_dict}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    # ==========================================================================
    # STAGE D: EXPORT 5 PUBLICATION FIGURES AT 300 DPI (ml_01..ml_05)
    # ==========================================================================
    print("\n=== STAGE D: EXPORTING 300 DPI ML FIGURES (ml_01..ml_05) ===")
    fig_paths = {
        "ml_01": str(_plot_ml_01_dataset_distribution()),
        "ml_02": str(_plot_ml_02_model_comparison(val_comp_df, test_comp_df, selected_model)),
        "ml_03": str(_plot_ml_03_confusion_matrix_best(best_preds_df, selected_model)),
        "ml_04": str(_plot_ml_04_confidence_and_triage(best_preds_df, selected_model)),
        "ml_05": str(_plot_ml_05_vn_zeroshot(vn_results_df, vn_preds_all)),
    }
    for k, fp in fig_paths.items():
        print(f"  [{k}] Saved -> {fp}")

    return {
        "locked_best_model": locked_meta,
        "val_comparison_path": str(VAL_COMPARISON_PATH),
        "test_comparison_path": str(TEST_COMPARISON_PATH),
        "vn_zeroshot_results_path": str(VN_ZEROSHOT_RESULTS_PATH),
        "test_predictions_best_path": str(TEST_PREDICTIONS_BEST_PATH),
        "figures": fig_paths,
    }


def main() -> None:
    evaluate_all_models()


if __name__ == "__main__":
    main()
