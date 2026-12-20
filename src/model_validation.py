"""Validation-only selection, artifact integrity and post-lock triage diagnostics.

These checks work in a checkout with no local transformer weights or PyTorch.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import (
    BEST_MODEL_META_PATH,
    MODEL_DISPLAY_NAMES,
    TEST_PREDICTIONS_BEST_PATH,
    TRIAGE_METRICS_PATH,
)


def select_best_model(val_comparison_df: pd.DataFrame) -> dict[str, Any]:
    """Pure validation-only model selector (Plan Section 5.2.1 & Section 6).

    Ranking priority:
      1. Highest validation F1-macro
      2. Highest validation Recall of `help_shelter`
      3. Lowest CPU inference latency per 1,000 messages
    """
    required_cols = {"model", "f1_macro", "recall_help_shelter", "cpu_latency_sec_per_1000"}
    missing = required_cols - set(val_comparison_df.columns)
    if missing:
        raise ValueError(f"val_comparison_df missing required columns: {sorted(missing)}")
    if val_comparison_df.empty:
        raise ValueError("val_comparison_df is empty")

    ranked = val_comparison_df.copy()
    ranked["_sort_f1"] = -ranked["f1_macro"].round(12)
    ranked["_sort_rec_hs"] = -ranked["recall_help_shelter"].round(12)
    ranked["_sort_lat"] = ranked["cpu_latency_sec_per_1000"].astype(float)
    ranked = ranked.sort_values(
        by=["_sort_f1", "_sort_rec_hs", "_sort_lat", "model"],
        ascending=[True, True, True, True],
        kind="mergesort",
    ).reset_index(drop=True)

    winner = ranked.iloc[0]
    model_key = str(winner["model"])
    return {
        "selected_model": model_key,
        "display_name": MODEL_DISPLAY_NAMES.get(model_key, model_key),
        "model_type": "transformer" if model_key == "xlm_roberta" else "classical",
        "input_text_column": "text_raw" if model_key == "xlm_roberta" else "text_clean",
        "val_f1_macro": float(winner["f1_macro"]),
        "val_recall_help_shelter": float(winner["recall_help_shelter"]),
        "val_cpu_latency_sec_per_1000": float(winner["cpu_latency_sec_per_1000"]),
        "ranking_order": ranked["model"].tolist(),
    }


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checkpoint_checksums(model_path: Path) -> dict[str, str]:
    """Hash a classical pipeline or the local transformer weights, config and tokenizer."""
    if model_path.is_file():
        return {model_path.name: file_sha256(model_path)}
    files = sorted(p for p in model_path.iterdir() if p.is_file())
    required = {"config.json", "tokenizer_config.json", "tokenizer.json"}
    missing = required.difference(p.name for p in files)
    if missing or not any(p.suffix in {".safetensors", ".bin"} for p in files):
        raise ValueError(f"Incomplete checkpoint: {model_path}")
    return {p.name: file_sha256(p) for p in files}


def verify_predictions(
    path: Path = TEST_PREDICTIONS_BEST_PATH,
    metadata_path: Path = BEST_MODEL_META_PATH,
) -> None:
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if file_sha256(path) != metadata.get("test_predictions_sha256"):
        raise ValueError(f"SHA-256 mismatch for {path}. Restore the locked predictions and metadata.")


def triage_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    """Count all tier-3 references, including rejected reports and wrong service labels."""
    urgent = predictions.loc[predictions["true_priority"] == 3]
    rows = []
    for label in ("all", "help_shelter", "deliver_supply"):
        group = urgent if label == "all" else urgent[urgent["true_label"] == label]
        escalated = group["pred_priority"] == 3
        correct = group["true_label"] == group["pred_label"]
        n = len(group)
        hits = int(escalated.sum())
        both = int((escalated & correct).sum())
        rows.append({
            "true_label": label,
            "true_tier_3": n,
            "predicted_tier_3_hits": hits,
            "missed_tier_3": n - hits,
            "recall_tier_3": hits / n if n else None,
            "correct_service_and_tier_3": both,
            "recall_service_and_tier_3": both / n if n else None,
        })
    return pd.DataFrame(rows)


def finalize_prediction_artifacts(locked_meta: dict[str, Any]) -> None:
    """Append the prediction checksum only after export. Preserve validation selection."""
    predictions = pd.read_csv(TEST_PREDICTIONS_BEST_PATH, encoding="utf-8")
    triage_metrics(predictions).to_csv(
        TRIAGE_METRICS_PATH, index=False, float_format="%.6f", lineterminator="\n"
    )
    locked_meta["test_predictions_sha256"] = file_sha256(TEST_PREDICTIONS_BEST_PATH)
    BEST_MODEL_META_PATH.write_text(
        json.dumps(locked_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
