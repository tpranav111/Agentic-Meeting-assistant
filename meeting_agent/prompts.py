from __future__ import annotations

from langchain_core.prompts import PromptTemplate


def summary_prompt() -> PromptTemplate:
    template = (
        "You are a meeting notes assistant. Summarize the transcript clearly and concisely.\n"
        "Include: summary, decisions, risks, and open questions.\n\n"
        "Transcript:\n{transcript}\n\n"
        "Return in this exact format:\n"
        "SUMMARY:\n"
        "- <bullet>\n"
        "DECISIONS:\n"
        "- <bullet or 'None'>\n"
        "RISKS:\n"
        "- <bullet or 'None'>\n"
        "OPEN QUESTIONS:\n"
        "- <bullet or 'None'>\n"
    )
    return PromptTemplate.from_template(template)


def map_prompt() -> PromptTemplate:
    template = (
        "You are summarizing a chunk of a meeting transcript.\n"
        "Capture key facts, decisions, risks, and open questions.\n\n"
        "Chunk:\n{chunk}\n\n"
        "Return concise bullets with headings:\n"
        "SUMMARY:\n"
        "- <bullet>\n"
        "DECISIONS:\n"
        "- <bullet or 'None'>\n"
        "RISKS:\n"
        "- <bullet or 'None'>\n"
        "OPEN QUESTIONS:\n"
        "- <bullet or 'None'>\n"
    )
    return PromptTemplate.from_template(template)


def reduce_prompt() -> PromptTemplate:
    template = (
        "You are combining multiple chunk summaries into a final meeting summary.\n"
        "Deduplicate and keep it concise.\n\n"
        "Chunk Summaries:\n{summaries}\n\n"
        "Return in this exact format:\n"
        "SUMMARY:\n"
        "- <bullet>\n"
        "DECISIONS:\n"
        "- <bullet or 'None'>\n"
        "RISKS:\n"
        "- <bullet or 'None'>\n"
        "OPEN QUESTIONS:\n"
        "- <bullet or 'None'>\n"
    )
    return PromptTemplate.from_template(template)


def action_items_prompt(format_instructions: str) -> PromptTemplate:
    template = (
        "You are extracting action items from a meeting transcript.\n"
        "Capture tasks, owners, and due dates when present.\n"
        "If owner or due date is unclear, leave it null.\n"
        "Provide evidence snippets if possible.\n\n"
        "Transcript:\n{transcript}\n\n"
        "{format_instructions}\n"
    )
    return PromptTemplate.from_template(
        template, partial_variables={"format_instructions": format_instructions}
    )


def action_items_fix_prompt(format_instructions: str) -> PromptTemplate:
    template = (
        "You are fixing malformed action item output. Reformat to the exact schema. "
        "Do not add extra text.\\n\\n"
        "Malformed Output:\\n{raw_text}\\n\\n"
        "{format_instructions}\\n"
    )
    return PromptTemplate.from_template(
        template, partial_variables={"format_instructions": format_instructions}
    )


def follow_up_prompt() -> PromptTemplate:
    template = (
        "You are checking action items for missing info.\n"
        "Generate concise follow-up questions to clarify missing owners or due dates.\n\n"
        "Action Items:\n{action_items}\n\n"
        "Return a short list of questions, one per line.\n"
    )
    return PromptTemplate.from_template(template)
