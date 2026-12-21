"""Read the GAML sources used by the simulation and identify them in run_manifest.csv."""

import hashlib
import re
from pathlib import Path

from src.config import GAMA_MODELS_DIR

ENTRY_POINT = GAMA_MODELS_DIR / "FloodCrowdsourcing.gaml"
_IMPORT = re.compile(r"""^[ \t]*import[ \t]+["']([^"']+\.gaml)["']""", re.MULTILINE)


def model_sources(entry: Path = ENTRY_POINT) -> dict[str, str]:
    """Follow local imports from the entry point, excluding unrelated models."""
    root = entry.resolve().parent
    sources: dict[str, str] = {}

    def visit(path: Path) -> None:
        name = path.relative_to(root).as_posix()
        if name in sources:
            return
        # Text mode normalizes Windows and Unix line endings to LF.
        text = path.read_text(encoding="utf-8")
        sources[name] = text
        for imported in _IMPORT.findall(text):
            visit((path.parent / imported).resolve())

    visit(entry.resolve())
    return sources


def model_sha256_lf(entry: Path = ENTRY_POINT) -> str:
    """Hash each relative filename and its LF-normalized source, in filename order."""
    digest = hashlib.sha256()
    for name, text in sorted(model_sources(entry).items()):
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(text.encode("utf-8") + b"\0")
    return digest.hexdigest()
