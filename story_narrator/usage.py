"""Token usage extraction, fallback estimation, live USD->INR FX fetching, and cost calculation."""

from __future__ import annotations

import json
import logging
import time
import urllib.request
from dataclasses import dataclass
from typing import Any, Literal

from story_narrator.models import TimingStats, TokenUsageEntry, UsageSummary

logger = logging.getLogger(__name__)

TTS_CONTEXT_WINDOW_LIMIT = 8192
GEMINI_IMAGE_CONTEXT_WINDOW_LIMIT = 131072
GEMINI_25_IMAGE_CONTEXT_WINDOW_LIMIT = 65536

DEFAULT_USD_TO_INR_RATE = 86.5
_FX_CACHE_TTL_SECONDS = 3600.0
_fx_cache: dict[str, Any] = {"rate": None, "source": "fallback", "fetched_at": 0.0}


def fetch_usd_to_inr_rate(*, force_refresh: bool = False, timeout_sec: float = 2.5) -> tuple[float, str]:
    """Fetch current live USD -> INR exchange rate with 1-hour cache and safe offline fallback."""
    now = time.time()
    if (
        not force_refresh
        and _fx_cache["rate"] is not None
        and (now - float(_fx_cache["fetched_at"])) < _FX_CACHE_TTL_SECONDS
    ):
        return float(_fx_cache["rate"]), str(_fx_cache["source"])

    endpoints = [
        ("https://open.er-api.com/v6/latest/USD", "open.er-api.com"),
        ("https://api.frankfurter.app/latest?from=USD&to=INR", "frankfurter.app"),
    ]
    for url, provider in endpoints:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "StoryNarrator/1.0"})
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            rates = data.get("rates") or {}
            inr = rates.get("INR")
            if isinstance(inr, (int, float)) and 40.0 < float(inr) < 200.0:
                rate = round(float(inr), 4)
                _fx_cache.update({"rate": rate, "source": f"live ({provider})", "fetched_at": now})
                return rate, f"live ({provider})"
        except Exception as exc:
            logger.debug("FX fetch from %s failed: %s", provider, exc)

    _fx_cache.update({"rate": DEFAULT_USD_TO_INR_RATE, "source": "fallback", "fetched_at": now})
    return DEFAULT_USD_TO_INR_RATE, "fallback"


@dataclass
class RawCallUsage:
    """Raw token metrics captured from a single Gemini API call (or restored from prior run)."""

    input_tokens: int = 0
    output_tokens: int = 0
    thoughts_tokens: int = 0
    total_tokens: int = 0
    peak_context_tokens: int = 0
    usage_source: Literal["api", "estimated", "cached"] = "estimated"
    prior_run_usage_source: Literal["api", "estimated"] | None = None


def raw_usage_from_checkpoint(usage_dict: dict[str, Any] | None) -> RawCallUsage | None:
    """Restore a cached stage's prior-run token counts from checkpoint.json."""
    if not isinstance(usage_dict, dict):
        return None
    in_tok = int(usage_dict.get("input_tokens") or 0)
    out_tok = int(usage_dict.get("output_tokens") or 0)
    thoughts_tok = int(usage_dict.get("thoughts_tokens") or 0)
    tot_tok = int(usage_dict.get("total_tokens") or (in_tok + out_tok + thoughts_tok))
    ctx_tok = int(usage_dict.get("context_window_tokens") or in_tok)
    if in_tok == 0 and out_tok == 0 and tot_tok == 0:
        return None

    orig_src = usage_dict.get("prior_run_usage_source") or usage_dict.get("usage_source")
    prior_src: Literal["api", "estimated"] = "api" if orig_src == "api" else "estimated"
    return RawCallUsage(
        input_tokens=in_tok,
        output_tokens=out_tok,
        thoughts_tokens=thoughts_tok,
        total_tokens=tot_tok,
        peak_context_tokens=ctx_tok,
        usage_source="cached",
        prior_run_usage_source=prior_src,
    )


def extract_usage_metadata(response: Any) -> RawCallUsage | None:
    """Extract real token counts from a google-genai response.usage_metadata object."""
    meta = getattr(response, "usage_metadata", None)
    if meta is None:
        return None

    prompt_tok = int(getattr(meta, "prompt_token_count", None) or 0)
    cand_tok = int(getattr(meta, "candidates_token_count", None) or 0)
    thoughts_tok = int(getattr(meta, "thoughts_token_count", None) or 0)
    total_tok = int(getattr(meta, "total_token_count", None) or (prompt_tok + cand_tok + thoughts_tok))

    if prompt_tok == 0 and cand_tok == 0 and total_tok == 0:
        return None

    return RawCallUsage(
        input_tokens=prompt_tok,
        output_tokens=cand_tok,
        thoughts_tokens=thoughts_tok,
        total_tokens=total_tok,
        peak_context_tokens=prompt_tok,
        usage_source="api",
    )


def estimate_text_tokens(text: str) -> int:
    """Estimate token count for mixed Devanagari/English text when API metadata is unavailable."""
    cleaned = text.strip()
    if not cleaned:
        return 0
    devanagari_chars = sum(1 for ch in cleaned if "\u0900" <= ch <= "\u097f")
    other_chars = len(cleaned) - devanagari_chars
    return max(1, int(round(devanagari_chars / 1.6 + other_chars / 4.0)))


def estimate_tts_usage(prompt_text: str, audio_duration_sec: float) -> RawCallUsage:
    """Fallback token estimate for TTS (Gemini audio outputs at 25 tokens/sec)."""
    in_tok = estimate_text_tokens(prompt_text)
    out_tok = max(1, int(round(max(0.0, audio_duration_sec) * 25.0)))
    return RawCallUsage(
        input_tokens=in_tok,
        output_tokens=out_tok,
        thoughts_tokens=0,
        total_tokens=in_tok + out_tok,
        peak_context_tokens=in_tok,
        usage_source="estimated",
    )


def estimate_image_usage(
    prompt_text: str,
    *,
    image_size: str = "2K",
    reference_images_count: int = 0,
) -> RawCallUsage:
    """Fallback token estimate for image generation calls (including multimodal ref images)."""
    in_tok = estimate_text_tokens(prompt_text) + reference_images_count * 384
    size_upper = image_size.upper()
    if size_upper == "4K":
        out_tok = 2000
    elif size_upper == "2K":
        out_tok = 1680
    else:
        out_tok = 1120
    return RawCallUsage(
        input_tokens=in_tok,
        output_tokens=out_tok,
        thoughts_tokens=0,
        total_tokens=in_tok + out_tok,
        peak_context_tokens=in_tok,
        usage_source="estimated",
    )


def get_context_window_limit(model: str, modality: Literal["audio", "image"]) -> int:
    """Return the model's input context window limit in tokens."""
    if modality == "audio":
        return TTS_CONTEXT_WINDOW_LIMIT
    lower = model.lower()
    if "2.5" in lower:
        return GEMINI_25_IMAGE_CONTEXT_WINDOW_LIMIT
    return GEMINI_IMAGE_CONTEXT_WINDOW_LIMIT


def estimate_call_cost_usd(
    *,
    model: str,
    modality: Literal["audio", "image"],
    input_tokens: int,
    output_tokens: int,
) -> float:
    """Estimate USD cost for a single TTS or image generation call."""
    lower = model.lower()
    if modality == "audio":
        return round((input_tokens * 1.00 + output_tokens * 20.00) / 1_000_000.0, 6)

    if lower.startswith("imagen"):
        return 0.02 if "fast" in lower else 0.04
    if "2.5" in lower:
        return round((input_tokens * 0.30 + output_tokens * 30.00) / 1_000_000.0, 6)

    return round((input_tokens * 0.50 + output_tokens * 60.00) / 1_000_000.0, 6)


def build_usage_summary(
    entries: list[TokenUsageEntry],
    timing: TimingStats,
    *,
    usd_to_inr_rate: float | None = None,
    fx_source: str | None = None,
) -> UsageSummary:
    """Aggregate per-stage TokenUsageEntry rows into full-story + this-run/prior-run totals."""
    ordered = sorted(entries, key=lambda e: (e.stage_order, 0 if e.modality == "audio" else 1))

    audio_entries = [e for e in ordered if e.modality == "audio"]
    image_entries = [e for e in ordered if e.modality == "image"]

    audio_in = sum(e.input_tokens for e in audio_entries)
    audio_out = sum(e.output_tokens for e in audio_entries)
    audio_tot = sum(e.total_tokens for e in audio_entries)
    audio_cost = round(sum(e.estimated_cost_usd for e in audio_entries), 6)

    image_in = sum(e.input_tokens for e in image_entries)
    image_out = sum(e.output_tokens for e in image_entries)
    image_tot = sum(e.total_tokens for e in image_entries)
    image_cost = round(sum(e.estimated_cost_usd for e in image_entries), 6)

    cached_entries = [e for e in ordered if e.is_cached or e.usage_source == "cached"]
    new_entries = [e for e in ordered if not (e.is_cached or e.usage_source == "cached")]

    cached_tokens = sum(e.total_tokens for e in cached_entries)
    new_tokens = sum(e.total_tokens for e in new_entries)
    cached_cost = round(sum(e.estimated_cost_usd for e in cached_entries), 6)
    new_cost = round(sum(e.estimated_cost_usd for e in new_entries), 6)

    rate = usd_to_inr_rate if usd_to_inr_rate is not None else DEFAULT_USD_TO_INR_RATE
    src = fx_source or "fallback"

    return UsageSummary(
        audio_input_tokens=audio_in,
        audio_output_tokens=audio_out,
        audio_total_tokens=audio_tot,
        audio_estimated_cost_usd=audio_cost,
        image_input_tokens=image_in,
        image_output_tokens=image_out,
        image_total_tokens=image_tot,
        image_estimated_cost_usd=image_cost,
        grand_total_tokens=audio_tot + image_tot,
        grand_estimated_cost_usd=round(audio_cost + image_cost, 6),
        new_tokens_this_run=new_tokens,
        cached_tokens_previous_run=cached_tokens,
        this_run_estimated_cost_usd=new_cost,
        previous_run_estimated_cost_usd=cached_cost,
        usd_to_inr_rate=rate,
        fx_source=src,
        timing=timing,
        entries=ordered,
    )
