# Meeting Agent

Agentic meeting notes summarizer using LangChain and local Hugging Face LLMs. It watches a folder for transcripts, plans a summarization strategy, extracts action items, generates follow-ups, and stores rich outputs to Markdown, JSON, and SQLite.

## Table of contents
- Overview
- Features
- Architecture
- Outputs
- Requirements
- Install
- Quick start
- Configuration
- CLI reference
- Watch mode details
- Input formats
- Action item extraction
- Logging and tracing
- Storage (SQLite)
- Troubleshooting
- Performance tuning
- Examples
- Development notes

## Overview
Meeting Agent processes transcripts (txt, md, vtt, srt) and produces:
- A structured summary with decisions, risks, and open questions
- Action items with owner, due date, evidence, and confidence
- Follow-up questions when key details are missing
- A trace log with per-stage timings and token counts
- A SQLite record for tracking across runs

Everything runs locally by default and can use your cached Hugging Face models.

## Features
- Agentic orchestration with planning (stuff vs map-reduce)
- Local HF model loading with cache control
- Folder watch (watchdog) or one-off batch runs
- Structured outputs (Markdown, JSON, SQLite)
- Follow-up question generation for missing owners/dates
- Trace logs (JSONL) with timings and tokens
- Heuristic action item extraction for "Action item:" lines

## Architecture
Key modules and responsibilities:
- `meeting_agent/cli.py`: CLI entrypoint and command routing
- `meeting_agent/config.py`: env/CLI settings and defaults
- `meeting_agent/llm.py`: HF model/tokenizer loading and LLM wrapper
- `meeting_agent/ingest.py`: transcript loading and caption cleanup
- `meeting_agent/prompts.py`: all prompt templates
- `meeting_agent/parsers.py`: Pydantic schemas for action items
- `meeting_agent/pipeline.py`: end-to-end processing flow
- `meeting_agent/storage.py`: SQLite schema and persistence
- `meeting_agent/watch.py`: folder watch and event handling
- `meeting_agent/utils.py`: hashing, normalization, helpers

Mermaid architecture diagram:
```mermaid
flowchart LR
  classDef io fill:#f7f3e8,stroke:#7a5c2e,stroke-width:1px,color:#2f2a1f;
  classDef core fill:#e8f1ff,stroke:#2b5c9e,stroke-width:1px,color:#132a45;
  classDef llm fill:#fbe7ef,stroke:#8b2f4c,stroke-width:1px,color:#3c1620;
  classDef store fill:#e8f7ef,stroke:#2f7a4b,stroke-width:1px,color:#173326;
  classDef trace fill:#f1e8ff,stroke:#5a2f8b,stroke-width:1px,color:#2a163c;

  subgraph IO[Inputs]
    A[Transcripts Folder]:::io
    B[.txt/.md/.vtt/.srt]:::io
  end

  subgraph Orchestration[Orchestration]
    C[CLI / Watcher]:::core
    D[Planner]:::core
    E[Pipeline]:::core
  end

  subgraph LLMs[LLM + Prompts]
    F[Summarize Chain]:::llm
    G[Action Item Chain]:::llm
    H[Follow-up Chain]:::llm
    I[HF Model Cache]:::llm
  end

  subgraph Outputs[Outputs]
    J[Markdown / JSON]:::store
    K[SQLite DB]:::store
    L[Trace Logs JSONL]:::trace
  end

  A --> B --> C --> D --> E
  E --> F --> J
  E --> G --> J
  E --> H --> J
  E --> K
  E --> L
  I -. local-only .-> F
  I -. local-only .-> G
  I -. local-only .-> H
```

Runtime flow (plan -> summarize -> extract -> persist):
```mermaid
flowchart TD
  A[Read Transcript] --> B[Compute Hash]
  B --> C{Already Seen?}
  C -- Yes --> D[Skip]
  C -- No --> E[Count Tokens]
  E --> F[Plan Strategy]
  F --> G[Summarize]
  F --> H[Extract Action Items]
  H --> I[Generate Follow-ups]
  G --> J[Render Outputs]
  H --> J
  I --> J
  J --> K[Write Markdown/JSON]
  J --> L[Write SQLite]
  J --> M[Append Trace Log]
```

Sequence (single transcript):
```mermaid
sequenceDiagram
  participant CLI as CLI/Watcher
  participant Ingest as Ingest
  participant Pipe as Pipeline
  participant LLM as LLM
  participant Store as Storage
  participant Out as Outputs
  CLI->>Ingest: load_transcript(path)
  Ingest-->>Pipe: text
  Pipe->>Pipe: hash + token_count + plan
  Pipe->>LLM: summarize(text)
  LLM-->>Pipe: summary
  Pipe->>Pipe: extract action items (heuristic or LLM)
  Pipe->>LLM: follow-ups if needed
  LLM-->>Pipe: questions
  Pipe->>Out: write .md/.json
  Pipe->>Store: insert/update SQLite
  Pipe->>Out: append logs/run.jsonl
```

## Outputs
Default outputs:
- Markdown: `outputs/<transcript_stem>.md`
- JSON: `outputs/<transcript_stem>.json`
- SQLite DB: `meeting_agent.db`
- Trace logs: `logs/run.jsonl`

All paths are configurable via CLI flags or environment variables.

## Requirements
- Python 3.10+
- Local cached HF model (recommended)
- Optional: `accelerate` for device map support

## Install
From the repo root:

```powershell
python -m pip install -e .
```

## Quick start

1) Set the model and cache (optional; defaults are safe):

```powershell
$env:MEETING_AGENT_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
$env:MEETING_AGENT_HF_CACHE_DIR = "C:\Users\Pranav Thorat\.cache\huggingface\hub"
```

2) Run once on a folder:

```powershell
meeting-agent --transcripts-dir .\transcripts --output-dir .\outputs --verbose
```

3) Watch a folder (agentic mode):

```powershell
meeting-agent --watch --transcripts-dir .\transcripts_watch --output-dir .\outputs_watch --verbose
```

## Configuration
Settings can be supplied by environment variables or CLI flags.

Environment variables:
- `MEETING_AGENT_MODEL_ID` (default: `Qwen/Qwen2.5-0.5B-Instruct`)
- `MEETING_AGENT_HF_CACHE_DIR` (default: `C:\Users\Pranav Thorat\.cache\huggingface\hub`)
- `MEETING_AGENT_TRANSCRIPTS_DIR` (default: `.\transcripts`)
- `MEETING_AGENT_OUTPUT_DIR` (default: `.\outputs`)
- `MEETING_AGENT_LOGS_DIR` (default: `.\logs`)
- `MEETING_AGENT_DB_PATH` (default: `.\meeting_agent.db`)
- `MEETING_AGENT_LOCAL_ONLY` (default: `true`)
- `MEETING_AGENT_TRUST_REMOTE_CODE` (default: `false`)
- `MEETING_AGENT_DEVICE_MAP` (default: `auto`)
- `MEETING_AGENT_MAX_NEW_TOKENS` (default: `600`)
- `MEETING_AGENT_TEMPERATURE` (default: `0.2`)
- `MEETING_AGENT_CHUNK_SIZE` (default: `1800`)
- `MEETING_AGENT_CHUNK_OVERLAP` (default: `200`)
- `MEETING_AGENT_LONG_DOC_TOKENS` (default: `3500`)
- `MEETING_AGENT_ACTION_CHUNK_TOKENS` (default: `3500`)
- `MEETING_AGENT_MIN_OWNER_REQUIRED` (default: `false`)

CLI flags mirror the above. Example:

```powershell
meeting-agent --model-id "Qwen/Qwen2.5-0.5B-Instruct" --max-new-tokens 200
```

## CLI reference

```text
meeting-agent [--transcripts-dir PATH]
             [--output-dir PATH]
             [--db-path PATH]
             [--model-id MODEL_ID]
             [--hf-cache-dir PATH]
             [--device-map VALUE]
             [--local-only | --no-local-only]
             [--trust-remote-code | --no-trust-remote-code]
             [--max-new-tokens N]
             [--temperature T]
             [--watch]
             [--force]
             [--verbose]
```

## Watch mode details
Watch mode:
- Processes existing transcripts once at startup
- Listens for file create/modify events
- Deduplicates using a content hash unless `--force` is set

## Input formats
Supported inputs:
- `.txt`, `.md`: loaded as-is
- `.vtt`, `.srt`: timestamps and caption metadata removed

## Action item extraction
Two-stage extraction:
1) Heuristic pass: captures explicit "Action item:" lines.
2) LLM pass: structured JSON output via Pydantic schema.

If JSON parse fails, a fix prompt attempts to reformat. If no actions are found, the list may be empty.

## Logging and tracing
Structured logs are emitted to the console and to `logs/run.jsonl`.

Example JSONL entry:
```json
{"event":"run_end","run_id":"meeting-2025-02-14-415621002","status":"ok","token_count":290,"summary_seconds":48.776,"action_item_seconds":0.0,"follow_up_seconds":0.0,"total_seconds":64.828,"action_items":4,"follow_up_questions":0}
```

Per-run metadata is also embedded into output JSON and Markdown under the `metadata` field.

## Storage (SQLite)
The pipeline stores structured records in `meeting_agent.db`.

Tables:
- `meetings`: path, content hash, summary, model id, created_at
- `action_items`: description, owner, due_date, confidence, evidence
- `follow_up_questions`: questions for missing info

If a transcript with the same content hash is processed again, the meeting row is updated and related items are replaced.

## Troubleshooting

Common issues:
- **Slow runs on CPU**: use a smaller model or reduce `MEETING_AGENT_MAX_NEW_TOKENS`.
- **Model not found**: set `MEETING_AGENT_MODEL_ID` to a cached model id.
- **Network calls**: set `MEETING_AGENT_LOCAL_ONLY=true` to force cache usage.
- **Watchdog thread errors**: ensure the latest code uses thread-safe SQLite.

## Performance tuning
- Use a smaller model (0.5B or 1.5B) for fast summaries.
- Reduce `MEETING_AGENT_MAX_NEW_TOKENS` to 200-300.
- Increase `MEETING_AGENT_LONG_DOC_TOKENS` to avoid map-reduce for small docs.
- If available, install `accelerate` and use a GPU with `MEETING_AGENT_DEVICE_MAP=auto`.

## Examples

Run on a single directory:
```powershell
meeting-agent --transcripts-dir .\transcripts --output-dir .\outputs --verbose
```

Watch mode:
```powershell
meeting-agent --watch --transcripts-dir .\transcripts_watch --output-dir .\outputs_watch --verbose
```

Custom logs directory:
```powershell
$env:MEETING_AGENT_LOGS_DIR = ".\logs"
meeting-agent --transcripts-dir .\transcripts --output-dir .\outputs
```

## Development notes
- Code is ASCII by default and avoids unnecessary dependencies.
- The pipeline is built around LangChain 1.x runnables.
- Outputs are deterministic when `MEETING_AGENT_TEMPERATURE=0`.
