from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os

DEFAULT_HF_CACHE = r"C:\Users\Pranav Thorat\.cache\huggingface\hub"


def _env_path(name: str, default: str) -> Path:
    value = os.getenv(name)
    return Path(value) if value else Path(default)


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y"}


@dataclass
class Settings:
    transcripts_dir: Path
    output_dir: Path
    db_path: Path
    model_id: str
    hf_cache_dir: Path
    local_files_only: bool
    trust_remote_code: bool
    device_map: str
    max_new_tokens: int
    temperature: float
    chunk_size: int
    chunk_overlap: int
    long_doc_token_threshold: int
    action_items_chunk_threshold: int
    min_owner_required: bool
    extensions: tuple[str, ...]
    logs_dir: Path


def load_settings() -> Settings:
    transcripts_dir = _env_path("MEETING_AGENT_TRANSCRIPTS_DIR", ".\\transcripts")
    output_dir = _env_path("MEETING_AGENT_OUTPUT_DIR", ".\\outputs")
    logs_dir = _env_path("MEETING_AGENT_LOGS_DIR", ".\\logs")
    db_path = _env_path("MEETING_AGENT_DB_PATH", ".\\meeting_agent.db")
    model_id = os.getenv("MEETING_AGENT_MODEL_ID", "Qwen/Qwen2.5-0.5B-Instruct")
    hf_cache_dir = _env_path("MEETING_AGENT_HF_CACHE_DIR", DEFAULT_HF_CACHE)

    return Settings(
        transcripts_dir=transcripts_dir,
        output_dir=output_dir,
        db_path=db_path,
        model_id=model_id,
        hf_cache_dir=hf_cache_dir,
        local_files_only=_env_bool("MEETING_AGENT_LOCAL_ONLY", True),
        trust_remote_code=_env_bool("MEETING_AGENT_TRUST_REMOTE_CODE", False),
        device_map=os.getenv("MEETING_AGENT_DEVICE_MAP", "auto"),
        max_new_tokens=int(os.getenv("MEETING_AGENT_MAX_NEW_TOKENS", "600")),
        temperature=float(os.getenv("MEETING_AGENT_TEMPERATURE", "0.2")),
        chunk_size=int(os.getenv("MEETING_AGENT_CHUNK_SIZE", "1800")),
        chunk_overlap=int(os.getenv("MEETING_AGENT_CHUNK_OVERLAP", "200")),
        long_doc_token_threshold=int(os.getenv("MEETING_AGENT_LONG_DOC_TOKENS", "3500")),
        action_items_chunk_threshold=int(
            os.getenv("MEETING_AGENT_ACTION_CHUNK_TOKENS", "3500")
        ),
        min_owner_required=_env_bool("MEETING_AGENT_MIN_OWNER_REQUIRED", False),
        extensions=(".txt", ".md", ".vtt", ".srt"),
        logs_dir=logs_dir,
    )
