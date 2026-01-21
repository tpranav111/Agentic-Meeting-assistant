from __future__ import annotations

from pathlib import Path
import hashlib
import re


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()


def normalize_action_text(text: str) -> str:
    normalized = re.sub(r"[^a-z0-9 ]", "", text.lower())
    return re.sub(r"\s+", " ", normalized).strip()


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
