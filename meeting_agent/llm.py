from __future__ import annotations

from dataclasses import dataclass
import logging

from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

try:
    from langchain_huggingface import HuggingFacePipeline

    _HFP_SOURCE = "langchain_huggingface"
except Exception:
    from langchain_community.llms import HuggingFacePipeline

    _HFP_SOURCE = "langchain_community"

from .config import Settings

logger = logging.getLogger(__name__)


@dataclass
class LLMResources:
    llm: HuggingFacePipeline
    tokenizer: AutoTokenizer


def _resolve_device_map(settings: Settings) -> str | None:
    device_map = settings.device_map
    if not device_map or device_map.lower() == "none":
        return None
    try:
        import accelerate  # noqa: F401
    except Exception:
        logger.warning(
            "accelerate not installed; ignoring device_map=%s and loading on default device",
            device_map,
        )
        return None
    return device_map


def build_llm(settings: Settings) -> LLMResources:
    logger.info("Loading tokenizer for model %s", settings.model_id)
    tokenizer = AutoTokenizer.from_pretrained(
        settings.model_id,
        cache_dir=str(settings.hf_cache_dir),
        local_files_only=settings.local_files_only,
        trust_remote_code=settings.trust_remote_code,
        use_fast=True,
    )

    logger.info("Loading model %s", settings.model_id)
    model_kwargs = {
        "cache_dir": str(settings.hf_cache_dir),
        "local_files_only": settings.local_files_only,
        "trust_remote_code": settings.trust_remote_code,
    }
    device_map = _resolve_device_map(settings)
    if device_map is not None:
        model_kwargs["device_map"] = device_map
    model = AutoModelForCausalLM.from_pretrained(settings.model_id, **model_kwargs)

    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    logger.info("Using HuggingFacePipeline from %s", _HFP_SOURCE)
    gen = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=settings.max_new_tokens,
        temperature=settings.temperature,
        do_sample=settings.temperature > 0,
        top_p=0.95,
        repetition_penalty=1.05,
        return_full_text=False,
    )

    llm = HuggingFacePipeline(pipeline=gen)
    return LLMResources(llm=llm, tokenizer=tokenizer)
