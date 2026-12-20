"""Fine-tune xlm-roberta-base on Figure Eight train.csv with val F1-macro checkpointing (Phase 2).

Specification (Plan V2.1, Section 5.2.1):
  - Backbone       : xlm-roberta-base (5 classes)
  - Input text     : text_raw (preserves casing/punctuation for multilingual transfer)
  - Loss           : CrossEntropyLoss with sqrt of balanced class weights sqrt(N / (K * N_c))
  - Base GPU config: max_length=128, batch_size=32, lr=2e-5, weight_decay=0.01,
                     warmup_ratio=0.1, epochs=4, bf16=True
  - OOM fallback   : automatically halves batch_size and doubles gradient accumulation
                     while keeping effective_batch_size=32, logging actual run config
  - Checkpoint     : saves best epoch by validation F1-macro to models/xlm_roberta_best/
  - Anti-leakage   : NEVER opens test.csv or vn_hue_zeroshot_50.csv
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import transformers
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.utils.class_weight import compute_class_weight
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)

from src.config import (
    ID_TO_LABEL,
    LABEL_NAMES,
    LABEL_TO_ID,
    ML_RESULTS_DIR,
    SEED,
    TRAIN_PATH,
    TRANSFORMER_MODEL_DIR,
    VAL_PATH,
    XLMR_MODEL_NAME,
    XLMR_TRAIN_CONFIG,
    compute_ml_triage_priority,
    ensure_directories,
)


def set_all_seeds(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class EncodedTextDataset(Dataset):
    """Pre-tokenized classification dataset for fast GPU training/eval."""

    def __init__(self, encodings: dict[str, list[list[int]]], labels: np.ndarray | None = None) -> None:
        self.input_ids = encodings["input_ids"]
        self.attention_mask = encodings["attention_mask"]
        self.labels = labels

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item: dict[str, Any] = {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
        }
        if self.labels is not None:
            item["labels"] = int(self.labels[idx])
        return item


def compute_sqrt_balanced_weights(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (balanced_weights, sqrt_balanced_weights) ordered by class ID 0..K-1."""
    classes = np.arange(len(LABEL_NAMES), dtype=int)
    balanced = compute_class_weight(class_weight="balanced", classes=classes, y=y)
    sqrt_w = np.sqrt(balanced)
    return balanced.astype(np.float64), sqrt_w.astype(np.float64)


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    labels = list(range(len(LABEL_NAMES)))
    per_class_recall = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    per_class_f1 = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    out: dict[str, float] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }
    for idx, name in enumerate(LABEL_NAMES):
        out[f"recall_{name}"] = float(per_class_recall[idx])
        out[f"f1_{name}"] = float(per_class_f1[idx])
    return out


@torch.inference_mode()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_bf16: bool,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Run evaluation pass and return (mean_loss, probs, y_true)."""
    model.eval()
    total_loss = 0.0
    total_count = 0
    probs_list: list[np.ndarray] = []
    labels_list: list[np.ndarray] = []

    for batch in loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)

        with torch.amp.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16
        ):
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits

        logits_f32 = logits.float()
        loss = criterion(logits_f32, labels)
        bs = int(labels.size(0))
        total_loss += float(loss.item()) * bs
        total_count += bs

        probs = torch.softmax(logits_f32, dim=-1).cpu().numpy()
        probs_list.append(probs)
        labels_list.append(labels.cpu().numpy())

    return (
        total_loss / max(1, total_count),
        np.vstack(probs_list),
        np.concatenate(labels_list),
    )


def download_pretrained_backbone(model_name: str = XLMR_MODEL_NAME) -> None:
    """Download and cache tokenizer + model weights locally without running training."""
    print(f"[HF] Downloading/verifying cached backbone '{model_name}' ...")
    AutoTokenizer.from_pretrained(model_name)
    AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(LABEL_NAMES),
        id2label=ID_TO_LABEL,
        label2id=LABEL_TO_ID,
    )
    print(f"[HF] Backbone '{model_name}' is ready in local cache.")


def _run_training_attempt(
    train_ds: EncodedTextDataset,
    val_ds: EncodedTextDataset,
    tokenizer: Any,
    sqrt_weights: np.ndarray,
    device: torch.device,
    use_bf16: bool,
    batch_size: int,
    grad_accum_steps: int,
    lr: float,
    weight_decay: float,
    warmup_ratio: float,
    epochs: int,
    local_files_only: bool,
) -> tuple[list[dict[str, Any]], int, float, np.ndarray, float]:
    """Execute one full training run with given batch_size / grad_accum_steps."""
    set_all_seeds(SEED)
    collator = DataCollatorWithPadding(tokenizer=tokenizer, pad_to_multiple_of=8 if use_bf16 else None)

    gen = torch.Generator()
    gen.manual_seed(SEED)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collator,
        generator=gen,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=min(64, batch_size * 2),
        shuffle=False,
        collate_fn=collator,
        pin_memory=(device.type == "cuda"),
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        XLMR_MODEL_NAME,
        num_labels=len(LABEL_NAMES),
        id2label=ID_TO_LABEL,
        label2id=LABEL_TO_ID,
        local_files_only=local_files_only,
        use_kernels=False,
    )
    if hasattr(model, "use_kernels"):
        model.use_kernels = False
    model.to(device)

    weight_tensor = torch.tensor(sqrt_weights, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weight_tensor)

    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias")
    param_groups = [
        {
            "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
            "weight_decay": weight_decay,
        },
        {
            "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(param_groups, lr=lr)

    steps_per_epoch = math.ceil(len(train_loader) / grad_accum_steps)
    total_opt_steps = steps_per_epoch * epochs
    warmup_steps = int(round(warmup_ratio * total_opt_steps))
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_opt_steps,
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    history: list[dict[str, Any]] = []
    best_key: tuple[float, float, float] = (-1.0, -1.0, -1e9)
    best_epoch = 0
    best_val_f1 = -1.0
    best_val_probs: np.ndarray | None = None

    for epoch in range(1, epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        n_seen = 0

        for step_idx, batch in enumerate(train_loader, start=1):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            with torch.amp.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16
            ):
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits

            loss = criterion(logits.float(), labels)
            bs = int(labels.size(0))
            running_loss += float(loss.item()) * bs
            n_seen += bs

            (loss / grad_accum_steps).backward()

            if step_idx % grad_accum_steps == 0 or step_idx == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        train_loss = running_loss / max(1, n_seen)
        val_loss, val_probs, y_val_true = evaluate_loader(
            model, val_loader, criterion, device, use_bf16
        )
        val_pred = np.argmax(val_probs, axis=1)
        val_m = _compute_metrics(y_val_true, val_pred)
        ep_sec = time.perf_counter() - t_ep

        ep_rec = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "val_loss": round(val_loss, 6),
            **{f"val_{k}": round(v, 6) for k, v in val_m.items()},
            "epoch_time_sec": round(ep_sec, 2),
        }
        history.append(ep_rec)

        cur_key = (val_m["f1_macro"], val_m["recall_help_shelter"], -val_loss)
        saved_flag = ""
        if cur_key > best_key:
            best_key = cur_key
            best_epoch = epoch
            best_val_f1 = val_m["f1_macro"]
            best_val_probs = val_probs.copy()
            TRANSFORMER_MODEL_DIR.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(TRANSFORMER_MODEL_DIR)
            tokenizer.save_pretrained(TRANSFORMER_MODEL_DIR)
            saved_flag = " [SAVED BEST]"

        print(
            f"  Epoch {epoch}/{epochs} ({ep_sec:.1f}s) | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"val_F1_macro={val_m['f1_macro']:.4f} | val_Acc={val_m['accuracy']:.4f} | "
            f"val_Recall(help_shelter)={val_m['recall_help_shelter']:.4f}{saved_flag}"
        )

    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
        if device.type == "cuda"
        else 0.0
    )

    del model, optimizer, scheduler
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    assert best_val_probs is not None
    return history, best_epoch, best_val_f1, best_val_probs, peak_vram_mb


def train_transformer(local_files_only: bool = False) -> dict[str, Any]:
    """Fine-tune XLM-RoBERTa-base with sqrt balanced class weights and val F1-macro selection."""
    ensure_directories()
    set_all_seeds(SEED)

    train_df = pd.read_csv(TRAIN_PATH, encoding="utf-8")
    val_df = pd.read_csv(VAL_PATH, encoding="utf-8")

    y_train = train_df["label_id"].to_numpy(dtype=int)
    y_val = val_df["label_id"].to_numpy(dtype=int)
    balanced_w, sqrt_w = compute_sqrt_balanced_weights(y_train)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = bool(XLMR_TRAIN_CONFIG["bf16"] and device.type == "cuda" and torch.cuda.is_bf16_supported())
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"

    max_length = int(XLMR_TRAIN_CONFIG["max_length"])
    target_eff_batch = int(XLMR_TRAIN_CONFIG["batch_size"])
    lr = float(XLMR_TRAIN_CONFIG["lr"])
    weight_decay = float(XLMR_TRAIN_CONFIG["weight_decay"])
    warmup_ratio = float(XLMR_TRAIN_CONFIG["warmup_ratio"])
    epochs = int(XLMR_TRAIN_CONFIG["epochs"])

    print("=== PHASE 2.1: FINE-TUNE XLM-ROBERTA-BASE (GPU + SQRT CLASS WEIGHTS) ===")
    print(f"  Device: {device} ({gpu_name}) | bf16={use_bf16} | max_length={max_length}")
    print(
        "  sqrt(N/(K*N_c)) weights: "
        + ", ".join(f"{LABEL_NAMES[i]}={sqrt_w[i]:.4f}" for i in range(len(LABEL_NAMES)))
    )

    tokenizer = AutoTokenizer.from_pretrained(XLMR_MODEL_NAME, local_files_only=local_files_only)
    train_enc = tokenizer(
        train_df["text_raw"].astype(str).tolist(),
        truncation=True,
        max_length=max_length,
        padding=False,
    )
    val_enc = tokenizer(
        val_df["text_raw"].astype(str).tolist(),
        truncation=True,
        max_length=max_length,
        padding=False,
    )
    train_ds = EncodedTextDataset(train_enc, y_train)
    val_ds = EncodedTextDataset(val_enc, y_val)

    # Automatic OOM fallback: (32, 1) -> (16, 2) -> (8, 4) preserving effective batch = 32
    attempt_configs = [(target_eff_batch, 1), (target_eff_batch // 2, 2), (target_eff_batch // 4, 4)]
    t_start = time.perf_counter()
    used_batch = target_eff_batch
    used_accum = 1
    history: list[dict[str, Any]] = []
    best_epoch = 0
    best_val_f1 = -1.0
    best_val_probs: np.ndarray | None = None
    peak_vram_mb = 0.0

    for bs, accum in attempt_configs:
        try:
            print(f"  Attempting batch_size={bs}, grad_accum_steps={accum} (effective={bs * accum}) ...")
            history, best_epoch, best_val_f1, best_val_probs, peak_vram_mb = _run_training_attempt(
                train_ds=train_ds,
                val_ds=val_ds,
                tokenizer=tokenizer,
                sqrt_weights=sqrt_w,
                device=device,
                use_bf16=use_bf16,
                batch_size=bs,
                grad_accum_steps=accum,
                lr=lr,
                weight_decay=weight_decay,
                warmup_ratio=warmup_ratio,
                epochs=epochs,
                local_files_only=local_files_only,
            )
            used_batch, used_accum = bs, accum
            break
        except torch.cuda.OutOfMemoryError:
            print(f"  [OOM] Out of VRAM at batch_size={bs}; falling back to smaller batch + grad_accum ...")
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
    else:
        raise RuntimeError("XLM-RoBERTa training failed due to GPU OOM on all batch configurations")

    total_sec = time.perf_counter() - t_start
    assert best_val_probs is not None

    # Save validation predictions for the best checkpoint
    pred_ids = np.argmax(best_val_probs, axis=1).astype(int)
    pred_labels = [ID_TO_LABEL[i] for i in pred_ids]
    pred_priorities = [
        compute_ml_triage_priority(lbl, txt)
        for lbl, txt in zip(pred_labels, val_df["text_raw"].tolist())
    ]
    val_preds_df = pd.DataFrame(
        {
            "id": val_df["id"].to_numpy(),
            "true_label": val_df["label"].to_numpy(),
            "true_label_id": val_df["label_id"].to_numpy(),
            "true_priority": val_df["priority"].to_numpy(),
            "pred_label": pred_labels,
            "pred_label_id": pred_ids,
            "pred_priority": pred_priorities,
            "confidence": np.max(best_val_probs, axis=1),
        }
    )
    for idx, name in enumerate(LABEL_NAMES):
        val_preds_df[f"prob_{name}"] = best_val_probs[:, idx]
    val_preds_path = ML_RESULTS_DIR / "val_preds_xlm_roberta.csv"
    val_preds_df.to_csv(val_preds_path, index=False, encoding="utf-8", lineterminator="\n")

    hist_csv_path = ML_RESULTS_DIR / "xlmr_train_history.csv"
    pd.DataFrame(history).to_csv(hist_csv_path, index=False, encoding="utf-8", lineterminator="\n")

    meta: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "model_name": XLMR_MODEL_NAME,
        "checkpoint_dir": str(TRANSFORMER_MODEL_DIR.relative_to(TRANSFORMER_MODEL_DIR.parent.parent)),
        "input_text_column": "text_raw",
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "actual_config": {
            "max_length": max_length,
            "batch_size": used_batch,
            "grad_accum_steps": used_accum,
            "effective_batch_size": used_batch * used_accum,
            "lr": lr,
            "weight_decay": weight_decay,
            "warmup_ratio": warmup_ratio,
            "epochs": epochs,
            "bf16": use_bf16,
            "loss": "CrossEntropyLoss(weight=sqrt(N/(K*N_c)))",
        },
        "class_weights_balanced_train": {
            LABEL_NAMES[i]: round(float(balanced_w[i]), 6) for i in range(len(LABEL_NAMES))
        },
        "class_weights_sqrt_train": {
            LABEL_NAMES[i]: round(float(sqrt_w[i]), 6) for i in range(len(LABEL_NAMES))
        },
        "hardware": {
            "device": str(device),
            "gpu_name": gpu_name,
            "peak_vram_mb": round(peak_vram_mb, 1),
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
        },
        "best_epoch": int(best_epoch),
        "best_val_f1_macro": round(float(best_val_f1), 6),
        "total_train_time_sec": round(float(total_sec), 2),
        "epoch_history": history,
    }
    meta_path = ML_RESULTS_DIR / "xlmr_train_history.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(
        f"\nSaved best checkpoint (epoch {best_epoch}, val F1-macro={best_val_f1:.4f}) "
        f"-> {TRANSFORMER_MODEL_DIR}"
    )
    print(f"Peak VRAM: {peak_vram_mb:.1f} MiB | Total time: {total_sec:.1f}s")
    print(f"Saved training metadata -> {meta_path}")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune XLM-RoBERTa-base on Figure Eight train.csv")
    parser.add_argument(
        "--download-only",
        action="store_true",
        help="Only download and cache xlm-roberta-base weights from HuggingFace Hub.",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Load xlm-roberta-base strictly from local HuggingFace cache.",
    )
    args = parser.parse_args()
    if args.download_only:
        download_pretrained_backbone(XLMR_MODEL_NAME)
    else:
        train_transformer(local_files_only=args.local_files_only)


if __name__ == "__main__":
    main()
