from __future__ import annotations

from pathlib import Path
import re


def load_transcript(path: Path) -> str:
    text = path.read_text(encoding="utf-8", errors="ignore")
    suffix = path.suffix.lower()
    if suffix in {".vtt", ".srt"}:
        return _clean_caption_text(text)
    return text


def _clean_caption_text(text: str) -> str:
    lines = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("WEBVTT"):
            continue
        if _is_timestamp_line(line):
            continue
        if re.match(r"^\d+$", line):
            continue
        lines.append(line)
    return " ".join(lines)


def _is_timestamp_line(line: str) -> bool:
    return bool(re.search(r"\d{2}:\d{2}:\d{2}[\.,]\d{3}", line))
