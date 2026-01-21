from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Iterable

from .config import load_settings, Settings
from .llm import build_llm
from .pipeline import process_transcript
from .storage import Storage
from .utils import ensure_dir
from .watch import watch_folder


def _configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )


def _iter_transcripts(folder: Path, extensions: Iterable[str]) -> list[Path]:
    if not folder.exists():
        return []
    return sorted(
        [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in extensions]
    )


def _apply_overrides(settings: Settings, args: argparse.Namespace) -> Settings:
    if args.transcripts_dir:
        settings.transcripts_dir = Path(args.transcripts_dir)
    if args.output_dir:
        settings.output_dir = Path(args.output_dir)
    if args.db_path:
        settings.db_path = Path(args.db_path)
    if args.model_id:
        settings.model_id = args.model_id
    if args.hf_cache_dir:
        settings.hf_cache_dir = Path(args.hf_cache_dir)
    if args.device_map:
        settings.device_map = args.device_map
    if args.local_only is not None:
        settings.local_files_only = args.local_only
    if args.trust_remote_code is not None:
        settings.trust_remote_code = args.trust_remote_code
    if args.max_new_tokens:
        settings.max_new_tokens = args.max_new_tokens
    if args.temperature is not None:
        settings.temperature = args.temperature
    return settings


def main() -> None:
    parser = argparse.ArgumentParser(description="Agentic meeting notes summarizer")
    parser.add_argument("--transcripts-dir", help="Folder with transcripts")
    parser.add_argument("--output-dir", help="Folder for outputs")
    parser.add_argument("--db-path", help="SQLite db path")
    parser.add_argument("--model-id", help="HF model id")
    parser.add_argument("--hf-cache-dir", help="HF cache dir")
    parser.add_argument("--device-map", help="Transformers device map")
    parser.add_argument(
        "--local-only",
        action=argparse.BooleanOptionalAction,
        help="Enable or disable local-only model loading",
    )
    parser.add_argument(
        "--trust-remote-code",
        action=argparse.BooleanOptionalAction,
        help="Allow models with remote code",
    )
    parser.add_argument("--max-new-tokens", type=int, help="Max new tokens")
    parser.add_argument("--temperature", type=float, help="Sampling temperature")
    parser.add_argument("--watch", action="store_true", help="Watch folder")
    parser.add_argument("--force", action="store_true", help="Reprocess even if seen")
    parser.add_argument("--verbose", action="store_true", help="Verbose logging")

    args = parser.parse_args()
    _configure_logging(args.verbose)

    settings = _apply_overrides(load_settings(), args)
    ensure_dir(settings.transcripts_dir)
    ensure_dir(settings.output_dir)
    ensure_dir(settings.logs_dir)

    resources = build_llm(settings)
    storage = Storage(settings.db_path)

    def handle(path: Path) -> None:
        process_transcript(path, settings, resources, storage, force=args.force)

    if args.watch:
        for path in _iter_transcripts(settings.transcripts_dir, settings.extensions):
            handle(path)
        watch_folder(settings, handle)
    else:
        for path in _iter_transcripts(settings.transcripts_dir, settings.extensions):
            handle(path)

    storage.close()


if __name__ == "__main__":
    main()
