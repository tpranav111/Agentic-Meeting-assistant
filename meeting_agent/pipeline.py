from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from time import perf_counter
from pathlib import Path
import json
import logging
import re
from typing import List

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.output_parsers import StrOutputParser

from .config import Settings
from .ingest import load_transcript
from .llm import LLMResources
from .parsers import ActionItem, build_action_item_parser
from .prompts import (
    summary_prompt,
    map_prompt,
    reduce_prompt,
    action_items_prompt,
    action_items_fix_prompt,
    follow_up_prompt,
)
from .storage import Storage
from .utils import ensure_dir, normalize_action_text, sha256_text

logger = logging.getLogger(__name__)


@dataclass
class Plan:
    mode: str
    token_count: int


@dataclass
class MeetingOutput:
    summary_text: str
    summary_sections: dict[str, List[str]]
    action_items: List[ActionItem]
    follow_up_questions: List[str]
    metadata: dict[str, str]


def plan_strategy(token_count: int, settings: Settings) -> Plan:
    mode = "map_reduce" if token_count > settings.long_doc_token_threshold else "stuff"
    return Plan(mode=mode, token_count=token_count)


def process_transcript(
    path: Path,
    settings: Settings,
    resources: LLMResources,
    storage: Storage,
    force: bool = False,
) -> MeetingOutput | None:
    run_id = f"{path.stem}-{int(perf_counter() * 1000)}"
    run_start = perf_counter()
    _log_event("run_start", run_id, {"path": str(path), "force": force}, settings)

    text = load_transcript(path)
    if not text.strip():
        logger.warning("Empty transcript: %s", path)
        _log_event("run_end", run_id, {"status": "empty"}, settings)
        return None

    ingest_tokens = len(resources.tokenizer.encode(text))
    content_hash = sha256_text(text)
    if not force and storage.has_hash(content_hash):
        logger.info("Skipping already processed file: %s", path)
        _log_event("run_end", run_id, {"status": "skipped"}, settings)
        return None

    plan = plan_strategy(ingest_tokens, settings)
    logger.info("Planning mode %s for %s (tokens=%s)", plan.mode, path, ingest_tokens)
    _log_event(
        "plan",
        run_id,
        {"mode": plan.mode, "token_count": ingest_tokens},
        settings,
    )

    summary_start = perf_counter()
    summary_text = _summarize(text, plan, resources, settings)
    summary_secs = perf_counter() - summary_start
    summary_sections = _parse_summary_sections(summary_text)

    actions_start = perf_counter()
    action_items = _extract_action_items(text, plan, resources, settings)
    actions_secs = perf_counter() - actions_start

    followups_start = perf_counter()
    follow_up_questions = _generate_follow_ups(action_items, resources, settings)
    followups_secs = perf_counter() - followups_start

    metadata = {
        "source": str(path),
        "model_id": settings.model_id,
        "processed_at": datetime.utcnow().isoformat() + "Z",
        "meeting_date": _infer_date_from_name(path.name) or "",
        "token_count": ingest_tokens,
        "timings_sec": {
            "summary": round(summary_secs, 3),
            "action_items": round(actions_secs, 3),
            "follow_ups": round(followups_secs, 3),
            "total": round(perf_counter() - run_start, 3),
        },
    }

    output = MeetingOutput(
        summary_text=summary_text,
        summary_sections=summary_sections,
        action_items=action_items,
        follow_up_questions=follow_up_questions,
        metadata=metadata,
    )

    _persist_outputs(path, output, settings, storage, content_hash)
    _log_event(
        "run_end",
        run_id,
        {
            "status": "ok",
            "token_count": ingest_tokens,
            "summary_seconds": round(summary_secs, 3),
            "action_item_seconds": round(actions_secs, 3),
            "follow_up_seconds": round(followups_secs, 3),
            "total_seconds": round(perf_counter() - run_start, 3),
            "action_items": len(action_items),
            "follow_up_questions": len(follow_up_questions),
        },
        settings,
    )
    return output


def _summarize(text: str, plan: Plan, resources: LLMResources, settings: Settings) -> str:
    if plan.mode == "stuff":
        chain = summary_prompt() | resources.llm | StrOutputParser()
        return chain.invoke({"transcript": text})

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap
    )
    docs = splitter.create_documents([text])
    map_chain = map_prompt() | resources.llm | StrOutputParser()
    chunk_summaries = [map_chain.invoke({"chunk": d.page_content}) for d in docs]

    reduce_chain = reduce_prompt() | resources.llm | StrOutputParser()
    return reduce_chain.invoke({"summaries": "\n\n".join(chunk_summaries)})


def _extract_action_items(
    text: str, plan: Plan, resources: LLMResources, settings: Settings
) -> List[ActionItem]:
    heuristic_items = _heuristic_action_items(text)
    if heuristic_items:
        return _dedupe_action_items(heuristic_items)

    parser = build_action_item_parser()
    prompt = action_items_prompt(parser.get_format_instructions())
    chain = prompt | resources.llm | StrOutputParser()

    if plan.token_count <= settings.action_items_chunk_threshold:
        items = _parse_action_items(chain.invoke({"transcript": text}), parser, resources)
        return items or _heuristic_action_items(text)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap
    )
    docs = splitter.create_documents([text])
    items: List[ActionItem] = []
    for d in docs:
        items.extend(
            _parse_action_items(
                chain.invoke({"transcript": d.page_content}), parser, resources
            )
        )

    items = _dedupe_action_items(items)
    return items or _heuristic_action_items(text)


def _parse_action_items(
    text: str, parser, resources: LLMResources
) -> List[ActionItem]:
    try:
        parsed = parser.parse(text)
        return parsed.items
    except Exception:
        fixed_text = _fix_action_items(text, parser, resources)
        if not fixed_text:
            logger.exception("Failed to parse action items")
            return []
        try:
            parsed = parser.parse(fixed_text)
            return parsed.items
        except Exception:
            logger.exception("Failed to parse action items after fix")
            return []


def _heuristic_action_items(transcript: str) -> List[ActionItem]:
    items: List[ActionItem] = []
    for line in transcript.splitlines():
        match = re.search(r"(?i)\baction item[s]?:\s*(.+)", line)
        if not match:
            continue
        raw = match.group(1).strip().rstrip(".")
        owner = None
        description = raw
        owner_match = re.match(r"^([A-Z][a-z]+)\s+(to|will)\s+(.+)", raw)
        if owner_match:
            owner = owner_match.group(1)
            description = owner_match.group(3).strip()
        due_match = re.search(r"\bby\s+([A-Za-z]+\s+\d{1,2})", raw)
        due_date = due_match.group(1) if due_match else None
        items.append(
            ActionItem(
                description=description,
                owner=owner,
                due_date=due_date,
                confidence=0.4,
                evidence=line.strip(),
            )
        )
    return items


def _fix_action_items(text: str, parser, resources: LLMResources) -> str | None:
    prompt = action_items_fix_prompt(parser.get_format_instructions())
    chain = prompt | resources.llm | StrOutputParser()
    try:
        return chain.invoke({"raw_text": text})
    except Exception:
        logger.exception("Failed to fix action items")
        return None


def _dedupe_action_items(items: List[ActionItem]) -> List[ActionItem]:
    seen = {}
    for item in items:
        key = normalize_action_text(item.description)
        if not key:
            continue
        if key not in seen:
            seen[key] = item
    return list(seen.values())


def _generate_follow_ups(
    items: List[ActionItem], resources: LLMResources, settings: Settings
) -> List[str]:
    missing = [
        item
        for item in items
        if (settings.min_owner_required and not item.owner) or not item.due_date
    ]
    if not missing:
        return []

    chain = follow_up_prompt() | resources.llm | StrOutputParser()
    questions_text = chain.invoke({"action_items": _format_action_items(missing)})
    return [q.strip("- ") for q in questions_text.splitlines() if q.strip()]


def _format_action_items(items: List[ActionItem]) -> str:
    lines = []
    for item in items:
        lines.append(
            f"- {item.description} (owner={item.owner or 'unknown'}, due={item.due_date or 'unknown'})"
        )
    return "\n".join(lines)


def _parse_summary_sections(text: str) -> dict[str, List[str]]:
    sections = {"SUMMARY": [], "DECISIONS": [], "RISKS": [], "OPEN QUESTIONS": []}
    current = None
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        header = line.rstrip(":").upper()
        if header in sections:
            current = header
            continue
        if current:
            sections[current].append(line.lstrip("- ").strip())
    return sections


def _persist_outputs(
    path: Path,
    output: MeetingOutput,
    settings: Settings,
    storage: Storage,
    content_hash: str,
) -> None:
    ensure_dir(settings.output_dir)
    stem = path.stem

    md_path = settings.output_dir / f"{stem}.md"
    json_path = settings.output_dir / f"{stem}.json"

    md_path.write_text(_render_markdown(output), encoding="utf-8")
    json_path.write_text(_render_json(output), encoding="utf-8")

    record = storage.insert_meeting(
        path=str(path),
        content_hash=content_hash,
        summary_md=output.summary_text,
        decisions="\n".join(output.summary_sections.get("DECISIONS", [])),
        risks="\n".join(output.summary_sections.get("RISKS", [])),
        open_questions="\n".join(output.summary_sections.get("OPEN QUESTIONS", [])),
        model_id=settings.model_id,
    )
    storage.insert_action_items(record.meeting_id, output.action_items)
    storage.insert_follow_up_questions(record.meeting_id, output.follow_up_questions)


def _render_markdown(output: MeetingOutput) -> str:
    lines = ["# Meeting Summary", ""]
    lines.extend(_render_section("Summary", output.summary_sections.get("SUMMARY", [])))
    lines.extend(_render_section("Decisions", output.summary_sections.get("DECISIONS", [])))
    lines.extend(_render_section("Risks", output.summary_sections.get("RISKS", [])))
    lines.extend(_render_section("Open Questions", output.summary_sections.get("OPEN QUESTIONS", [])))

    lines.append("## Action Items")
    if output.action_items:
        for item in output.action_items:
            owner = item.owner or "Unassigned"
            due = item.due_date or "No due date"
            lines.append(
                f"- {item.description} (owner: {owner}, due: {due}, confidence: {item.confidence:.2f})"
            )
    else:
        lines.append("- None")

    lines.append("")
    lines.append("## Follow-up Questions")
    if output.follow_up_questions:
        for q in output.follow_up_questions:
            lines.append(f"- {q}")
    else:
        lines.append("- None")

    lines.append("")
    lines.append("## Metadata")
    for key, value in output.metadata.items():
        if value:
            lines.append(f"- {key}: {value}")
    return "\n".join(lines)


def _render_section(title: str, items: List[str]) -> List[str]:
    lines = [f"## {title}"]
    if items:
        lines.extend([f"- {item}" for item in items if item])
    else:
        lines.append("- None")
    lines.append("")
    return lines


def _render_json(output: MeetingOutput) -> str:
    payload = {
        "metadata": output.metadata,
        "summary": output.summary_sections,
        "action_items": [item.dict() for item in output.action_items],
        "follow_up_questions": output.follow_up_questions,
    }
    return json.dumps(payload, indent=2)


def _infer_date_from_name(name: str) -> str | None:
    match = re.search(r"(\d{4}-\d{2}-\d{2})", name)
    if match:
        return match.group(1)
    match = re.search(r"(\d{8})", name)
    if match:
        value = match.group(1)
        return f"{value[0:4]}-{value[4:6]}-{value[6:8]}"
    return None


def _log_event(event: str, run_id: str, data: dict, settings: Settings) -> None:
    payload = {"event": event, "run_id": run_id, **data}
    logger.info("EVENT %s", json.dumps(payload, ensure_ascii=True))
    try:
        ensure_dir(settings.logs_dir)
        log_path = settings.logs_dir / "run.jsonl"
        with log_path.open("a", encoding="utf-8", errors="ignore") as handle:
            handle.write(json.dumps(payload, ensure_ascii=True) + "\n")
    except Exception:
        logger.exception("Failed to write run log")
