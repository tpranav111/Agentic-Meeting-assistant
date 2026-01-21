from __future__ import annotations

from pathlib import Path
import logging
import time
from typing import Callable, Iterable

try:
    from watchdog.events import FileSystemEventHandler
    from watchdog.observers import Observer

    WATCHDOG_AVAILABLE = True
except Exception:
    WATCHDOG_AVAILABLE = False

from .config import Settings

logger = logging.getLogger(__name__)


def watch_folder(
    settings: Settings,
    handler: Callable[[Path], None],
    poll_interval: float = 2.0,
) -> None:
    if WATCHDOG_AVAILABLE:
        _watch_with_watchdog(settings, handler)
    else:
        _watch_with_polling(settings, handler, poll_interval)


def _watch_with_watchdog(settings: Settings, handler: Callable[[Path], None]) -> None:
    logger.info("Watching %s with watchdog", settings.transcripts_dir)

    class Handler(FileSystemEventHandler):
        def on_created(self, event):
            if event.is_directory:
                return
            path = Path(event.src_path)
            if path.suffix.lower() in settings.extensions:
                logger.info("Detected transcript: %s", path)
                handler(path)

        def on_modified(self, event):
            if event.is_directory:
                return
            path = Path(event.src_path)
            if path.suffix.lower() in settings.extensions:
                logger.info("Detected transcript update: %s", path)
                handler(path)

    observer = Observer()
    observer.schedule(Handler(), str(settings.transcripts_dir), recursive=False)
    observer.start()
    try:
        while True:
            time.sleep(1)
    finally:
        observer.stop()
        observer.join()


def _watch_with_polling(
    settings: Settings,
    handler: Callable[[Path], None],
    poll_interval: float,
) -> None:
    logger.info("Watching %s with polling", settings.transcripts_dir)
    seen = set()
    while True:
        for path in _iter_transcripts(settings.transcripts_dir, settings.extensions):
            if path not in seen:
                seen.add(path)
                handler(path)
        time.sleep(poll_interval)


def _iter_transcripts(folder: Path, extensions: Iterable[str]) -> Iterable[Path]:
    if not folder.exists():
        return []
    return [
        p
        for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in extensions
    ]
