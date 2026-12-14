"""Download the open Figure Eight / Appen Disaster Response Messages CSVs.

Saves:
  - data/raw/disaster_messages.csv   (~26,248 rows; cols: id, message, original, genre)
  - data/raw/disaster_categories.csv (~26,248 rows; cols: id, categories)

Includes multi-mirror fallback plus automatic schema, row-count, and SHA-256 verification.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import pandas as pd
import requests

from src.config import RAW_CATEGORIES_PATH, RAW_MESSAGES_PATH, ensure_directories

MIN_EXPECTED_ROWS = 26_000

FILE_SPECS: dict[str, dict[str, object]] = {
    "disaster_messages.csv": {
        "dest": RAW_MESSAGES_PATH,
        "required_cols": ["id", "message", "original", "genre"],
        "urls": [
            "https://raw.githubusercontent.com/PeterSchuld/Disaster-Response-Pipeline-/master/data/disaster_messages.csv",
            "https://raw.githubusercontent.com/PeterSchuld/Disaster-Response-Pipeline-/main/data/disaster_messages.csv",
            "https://raw.githubusercontent.com/Ankit-Kumar-Saini/Disaster-Response-NLP-Pipeline/master/data/disaster_messages.csv",
            "https://raw.githubusercontent.com/Ankit-Kumar-Saini/Disaster-Response-NLP-Pipeline/main/data/disaster_messages.csv",
            "https://raw.githubusercontent.com/udacity/DSND_Term2/master/project_files/disaster_messages.csv",
        ],
    },
    "disaster_categories.csv": {
        "dest": RAW_CATEGORIES_PATH,
        "required_cols": ["id", "categories"],
        "urls": [
            "https://raw.githubusercontent.com/PeterSchuld/Disaster-Response-Pipeline-/master/data/disaster_categories.csv",
            "https://raw.githubusercontent.com/PeterSchuld/Disaster-Response-Pipeline-/main/data/disaster_categories.csv",
            "https://raw.githubusercontent.com/Ankit-Kumar-Saini/Disaster-Response-NLP-Pipeline/master/data/disaster_categories.csv",
            "https://raw.githubusercontent.com/Ankit-Kumar-Saini/Disaster-Response-NLP-Pipeline/main/data/disaster_categories.csv",
            "https://raw.githubusercontent.com/udacity/DSND_Term2/master/project_files/disaster_categories.csv",
        ],
    },
}


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 256), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_csv(path: Path, required_cols: list[str]) -> tuple[int, str, int]:
    """Validate CSV columns and minimum row count; return (rows, sha256, bytes)."""
    df = pd.read_csv(path, low_memory=False)
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"{path.name} missing required columns: {missing}")
    if len(df) < MIN_EXPECTED_ROWS:
        raise ValueError(
            f"{path.name} has only {len(df):,} rows (expected >= {MIN_EXPECTED_ROWS:,})"
        )
    return int(len(df)), sha256_file(path), int(path.stat().st_size)


def download_with_mirrors(
    filename: str, dest: Path, urls: list[str], required_cols: list[str], force: bool = False
) -> dict[str, object]:
    """Download a raw CSV from the first working mirror and validate it."""
    if dest.exists() and not force:
        try:
            rows, digest, size_bytes = validate_csv(dest, required_cols)
            print(
                f"[SKIP] {filename} already verified: {rows:,} rows | "
                f"{size_bytes:,} bytes | sha256={digest[:16]}..."
            )
            return {
                "file": filename,
                "source": "cached",
                "rows": rows,
                "bytes": size_bytes,
                "sha256": digest,
            }
        except Exception as exc:  # noqa: BLE001
            print(f"[WARN] Existing {filename} failed validation ({exc}); re-downloading.")

    tmp_path = dest.with_suffix(".csv.tmp")
    headers = {"User-Agent": "FloodCrowdsourcingDATN/1.0"}
    last_err: Exception | None = None

    for url in urls:
        try:
            print(f"[GET]  {filename} <- {url}")
            with requests.get(url, headers=headers, stream=True, timeout=60) as resp:
                resp.raise_for_status()
                with tmp_path.open("wb") as fh:
                    for chunk in resp.iter_content(chunk_size=1024 * 256):
                        if chunk:
                            fh.write(chunk)
            rows, digest, size_bytes = validate_csv(tmp_path, required_cols)
            tmp_path.replace(dest)
            print(
                f"[OK]   {filename}: {rows:,} rows | {size_bytes:,} bytes | sha256={digest}"
            )
            return {
                "file": filename,
                "source": url,
                "rows": rows,
                "bytes": size_bytes,
                "sha256": digest,
            }
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            print(f"[FAIL] {url} -> {exc}")
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    raise RuntimeError(f"Could not download valid {filename} from any mirror: {last_err}")


def download_all(force: bool = False) -> list[dict[str, object]]:
    """Ensure both Figure Eight raw CSV files exist and pass integrity checks."""
    ensure_directories()
    results = []
    for filename, spec in FILE_SPECS.items():
        results.append(
            download_with_mirrors(
                filename=filename,
                dest=spec["dest"],  # type: ignore[arg-type]
                urls=spec["urls"],  # type: ignore[arg-type]
                required_cols=spec["required_cols"],  # type: ignore[arg-type]
                force=force,
            )
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Figure Eight disaster response CSVs.")
    parser.add_argument("--force", action="store_true", help="Re-download even if cached files are valid.")
    args = parser.parse_args()
    download_all(force=args.force)


if __name__ == "__main__":
    main()
