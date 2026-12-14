"""Clean Figure Eight / Appen Disaster Response CSVs, map 5 labels, and split.

Outputs:
  - data/processed/clean_dataset.csv
  - data/processed/train.csv (70% stratified, seed=42)
  - data/processed/val.csv   (15% stratified, seed=42)
  - data/processed/test.csv  (15% stratified, seed=42)
  - data/processed/preprocess_stats.json
"""

from __future__ import annotations

import html
import json
import re
from typing import Any

import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

from src.config import (
    CLEAN_DATASET_PATH,
    LABEL_BASE_PRIORITY,
    LABEL_MAPPING_RULES,
    LABEL_NAMES,
    LABEL_TO_ID,
    MEDICAL_ESCALATION_COL,
    PREPROCESS_STATS_PATH,
    RAW_CATEGORIES_PATH,
    RAW_MESSAGES_PATH,
    SEED,
    TEST_PATH,
    TEST_RATIO,
    TRAIN_PATH,
    TRAIN_RATIO,
    VAL_PATH,
    VAL_RATIO,
    ensure_directories,
)

URL_RE = re.compile(r"(?:https?://|www\.)\S+", flags=re.IGNORECASE)
NON_ALPHA_RE = re.compile(r"[^a-z\s]+")
WHITESPACE_RE = re.compile(r"\s+")


def clean_text_raw(text: Any) -> str:
    """Light normalization for multilingual Transformer input (keeps casing/punctuation)."""
    if not isinstance(text, str):
        return ""
    value = html.unescape(text)
    value = URL_RE.sub(" ", value)
    value = WHITESPACE_RE.sub(" ", value).strip()
    return value


def clean_text_tfidf(text_raw: str) -> str:
    """Lowercase ASCII-letter normalization for TF-IDF classical baselines."""
    value = text_raw.lower()
    value = URL_RE.sub(" ", value)
    value = NON_ALPHA_RE.sub(" ", value)
    value = WHITESPACE_RE.sub(" ", value).strip()
    return value


def expand_categories(categories_df: pd.DataFrame) -> pd.DataFrame:
    """Parse Figure Eight semicolon-delimited 'col-0;col-1;...' strings into integer columns."""
    split_cols = categories_df["categories"].astype(str).str.split(";", expand=True)
    first_row = split_cols.iloc[0]
    col_names = [entry.rsplit("-", 1)[0].strip() for entry in first_row]
    split_cols.columns = col_names

    for col in col_names:
        split_cols[col] = (
            split_cols[col].astype(str).str.rsplit("-", n=1).str[-1].astype(int)
        )

    return pd.concat([categories_df[["id"]].reset_index(drop=True), split_cols.reset_index(drop=True)], axis=1)


def map_row_label_and_priority(row: pd.Series) -> tuple[str, int]:
    """Apply strict life-safety priority mapping from 36 binary flags to 5 disjoint classes."""
    for label, source_cols in LABEL_MAPPING_RULES:
        if any(int(row[col]) == 1 for col in source_cols):
            priority = LABEL_BASE_PRIORITY[label]
            if label == "deliver_supply" and int(row[MEDICAL_ESCALATION_COL]) == 1:
                priority = 3
            return label, priority
    return "irrelevant", LABEL_BASE_PRIORITY["irrelevant"]


def class_distribution(df: pd.DataFrame) -> dict[str, dict[str, float | int]]:
    """Return counts and percentages ordered by LABEL_NAMES."""
    total = len(df)
    counts = df["label"].value_counts()
    return {
        label: {
            "count": int(counts.get(label, 0)),
            "pct": round(100.0 * int(counts.get(label, 0)) / total, 2) if total else 0.0,
        }
        for label in LABEL_NAMES
    }


def preprocess() -> dict[str, Any]:
    """Execute full cleaning, label mapping, deduplication, and stratified splitting."""
    ensure_directories()

    if not RAW_MESSAGES_PATH.exists() or not RAW_CATEGORIES_PATH.exists():
        raise FileNotFoundError(
            "Missing raw dataset files. Run `python -m src.data_download` first."
        )

    messages_raw = pd.read_csv(RAW_MESSAGES_PATH)
    categories_raw = pd.read_csv(RAW_CATEGORIES_PATH)

    stats: dict[str, Any] = {
        "seed": SEED,
        "raw_messages_rows": int(len(messages_raw)),
        "raw_categories_rows": int(len(categories_raw)),
    }

    messages_dedup = messages_raw.drop_duplicates(subset=["id"], keep="first")
    categories_dedup = categories_raw.drop_duplicates(subset=["id"], keep="first")
    stats["duplicate_message_ids_dropped"] = int(len(messages_raw) - len(messages_dedup))
    stats["duplicate_category_ids_dropped"] = int(len(categories_raw) - len(categories_dedup))

    categories_expanded = expand_categories(categories_dedup)
    category_cols = [c for c in categories_expanded.columns if c != "id"]
    stats["num_source_category_cols"] = int(len(category_cols))

    required_cols = {"related", MEDICAL_ESCALATION_COL}
    for _, cols in LABEL_MAPPING_RULES:
        required_cols.update(cols)
    missing_cols = sorted(required_cols - set(category_cols))
    if missing_cols:
        raise ValueError(f"Missing expected category columns: {missing_cols}")

    df = messages_dedup.merge(categories_expanded, on="id", how="inner")
    df = df.sort_values("id", kind="mergesort").reset_index(drop=True)
    stats["merged_unique_id_rows"] = int(len(df))

    # Drop anomalous related == 2 entries
    mask_related_2 = df["related"] == 2
    stats["related_eq_2_dropped"] = int(mask_related_2.sum())
    df = df.loc[~mask_related_2].copy()

    # Ensure all category columns are strictly binary {0, 1}
    non_binary_cols = {}
    for col in category_cols:
        unique_vals = sorted(int(v) for v in df[col].unique())
        if not set(unique_vals).issubset({0, 1}):
            non_binary_cols[col] = unique_vals
            df[col] = (df[col] > 0).astype(int)
    stats["non_binary_cols_clamped"] = non_binary_cols

    # Text cleaning for Transformer (text_raw) and TF-IDF (text_clean)
    df["text_raw"] = df["message"].apply(clean_text_raw)
    df["text_clean"] = df["text_raw"].apply(clean_text_tfidf)
    df["genre"] = df["genre"].fillna("unknown").astype(str).str.strip()

    # Drop empty / symbol-only messages (fewer than 2 alphabetic letters in text_clean)
    valid_text_mask = (df["text_raw"].str.len() > 0) & (
        df["text_clean"].str.replace(" ", "", regex=False).str.len() >= 2
    )
    stats["empty_or_symbol_only_dropped"] = int((~valid_text_mask).sum())
    df = df.loc[valid_text_mask].copy()

    # Map 36 binary indicators -> disjoint 5-class taxonomy with strict priority order
    mapped = df.apply(map_row_label_and_priority, axis=1)
    df["label"] = [item[0] for item in mapped]
    df["priority"] = [int(item[1]) for item in mapped]
    df["label_id"] = df["label"].map(LABEL_TO_ID).astype(int)
    df["medical_help"] = df[MEDICAL_ESCALATION_COL].astype(int)
    stats["rows_before_text_dedup"] = int(len(df))

    # Drop duplicate text_clean before splitting to guarantee zero train/val/test leakage
    df = df.drop_duplicates(subset=["text_clean"], keep="first").reset_index(drop=True)
    stats["duplicate_text_clean_dropped"] = int(stats["rows_before_text_dedup"] - len(df))
    stats["clean_dataset_rows"] = int(len(df))

    output_cols = [
        "id",
        "genre",
        "text_raw",
        "text_clean",
        "label",
        "label_id",
        "priority",
        "medical_help",
    ]
    clean_df = df[output_cols].copy()

    # Stratified split: 70% train / 15% val / 15% test
    assert abs((TRAIN_RATIO + VAL_RATIO + TEST_RATIO) - 1.0) < 1e-9
    sss_train = StratifiedShuffleSplit(
        n_splits=1, train_size=TRAIN_RATIO, random_state=SEED
    )
    train_idx, temp_idx = next(sss_train.split(clean_df, clean_df["label"]))
    train_df = clean_df.iloc[train_idx].reset_index(drop=True)
    temp_df = clean_df.iloc[temp_idx].reset_index(drop=True)

    relative_test_size = TEST_RATIO / (VAL_RATIO + TEST_RATIO)
    sss_val_test = StratifiedShuffleSplit(
        n_splits=1, test_size=relative_test_size, random_state=SEED
    )
    val_idx, test_idx = next(sss_val_test.split(temp_df, temp_df["label"]))
    val_df = temp_df.iloc[val_idx].reset_index(drop=True)
    test_df = temp_df.iloc[test_idx].reset_index(drop=True)

    # Leakage & null assertions
    train_set = set(train_df["text_clean"])
    val_set = set(val_df["text_clean"])
    test_set = set(test_df["text_clean"])
    assert len(train_set & val_set) == 0, "Leakage between train and val!"
    assert len(train_set & test_set) == 0, "Leakage between train and test!"
    assert len(val_set & test_set) == 0, "Leakage between val and test!"
    assert not clean_df.isna().any().any(), "Unexpected NaN in clean_dataset!"

    clean_df.to_csv(CLEAN_DATASET_PATH, index=False, encoding="utf-8", lineterminator="\n")
    train_df.to_csv(TRAIN_PATH, index=False, encoding="utf-8", lineterminator="\n")
    val_df.to_csv(VAL_PATH, index=False, encoding="utf-8", lineterminator="\n")
    test_df.to_csv(TEST_PATH, index=False, encoding="utf-8", lineterminator="\n")

    deliver_med_escalated = int(
        ((clean_df["label"] == "deliver_supply") & (clean_df["priority"] == 3)).sum()
    )
    stats["deliver_supply_escalated_to_p3"] = deliver_med_escalated
    stats["splits"] = {
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "test_rows": int(len(test_df)),
    }
    stats["distributions"] = {
        "clean": class_distribution(clean_df),
        "train": class_distribution(train_df),
        "val": class_distribution(val_df),
        "test": class_distribution(test_df),
    }
    stats["priority_distribution_clean"] = {
        str(k): int(v)
        for k, v in clean_df["priority"].value_counts().sort_index().items()
    }

    PREPROCESS_STATS_PATH.write_text(
        json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return stats


def main() -> None:
    stats = preprocess()
    print("=== PREPROCESSING SUMMARY ===")
    print(f"Raw messages rows               : {stats['raw_messages_rows']:,}")
    print(f"Raw categories rows             : {stats['raw_categories_rows']:,}")
    print(f"Duplicate message IDs dropped   : {stats['duplicate_message_ids_dropped']:,}")
    print(f"Duplicate category IDs dropped  : {stats['duplicate_category_ids_dropped']:,}")
    print(f"Merged unique-ID rows           : {stats['merged_unique_id_rows']:,}")
    print(f"Anomalous related == 2 dropped  : {stats['related_eq_2_dropped']:,}")
    print(f"Empty / symbol-only dropped     : {stats['empty_or_symbol_only_dropped']:,}")
    print(f"Duplicate text_clean dropped    : {stats['duplicate_text_clean_dropped']:,}")
    print(f"Final clean_dataset rows        : {stats['clean_dataset_rows']:,}")
    print(
        f"deliver_supply escalated to p=3 : {stats['deliver_supply_escalated_to_p3']:,}"
    )
    print(
        f"Splits (train / val / test)     : "
        f"{stats['splits']['train_rows']:,} / "
        f"{stats['splits']['val_rows']:,} / "
        f"{stats['splits']['test_rows']:,}"
    )
    print("\nClass distribution (clean_dataset):")
    for label in LABEL_NAMES:
        info = stats["distributions"]["clean"][label]
        print(f"  {label:<16s}: {info['count']:>6,d} ({info['pct']:>5.2f}%)")
    print(f"\nSaved stats -> {PREPROCESS_STATS_PATH}")


if __name__ == "__main__":
    main()
