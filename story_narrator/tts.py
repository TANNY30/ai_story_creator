"""Gemini 3.1 Flash TTS narrator with Algenib voice and WAV/PCM utilities."""

from __future__ import annotations

import base64
import logging
import re
import time
import wave
from pathlib import Path
from typing import Protocol

from google import genai
from google.genai import types

from story_narrator.usage import RawCallUsage, estimate_tts_usage, extract_usage_metadata

logger = logging.getLogger(__name__)

_RATE_RE = re.compile(r"rate=(\d+)", re.IGNORECASE)
_CHANNELS_RE = re.compile(r"channels=(\d+)", re.IGNORECASE)

# Conservative character limit per single TTS call so Devanagari text stays well below
# Gemini 3.1 Flash TTS's 8,192 input-token and 16,384 output-token ceilings.
MAX_CHARS_PER_TTS_CHUNK = 3200


class TTSBackend(Protocol):
    """Protocol implemented by GeminiTTSNarrator (and test fakes)."""

    def synthesize_to_wav(
        self,
        text: str,
        output_path: Path,
        *,
        story_name: str | None = None,
        include_story_name: bool = False,
    ) -> float:
        """Synthesize text to a WAV file and return duration in seconds."""
        ...


def parse_pcm_params(mime_type: str | None) -> tuple[int, int, int]:
    """Extract (sample_rate, channels, sample_width_bytes) from an audio MIME type.

    Gemini Flash TTS preview defaults to raw 16-bit signed mono PCM at 24 kHz
    (audio/L16;codec=pcm;rate=24000).
    """
    sample_rate = 24000
    channels = 1
    sample_width = 2

    if mime_type:
        m_rate = _RATE_RE.search(mime_type)
        if m_rate:
            sample_rate = int(m_rate.group(1))
        m_ch = _CHANNELS_RE.search(mime_type)
        if m_ch:
            channels = int(m_ch.group(1))
        lower = mime_type.lower()
        if "l8" in lower:
            sample_width = 1
        elif "l24" in lower:
            sample_width = 3
        elif "l32" in lower:
            sample_width = 4

    return sample_rate, channels, sample_width


def save_audio_bytes_as_wav(
    audio_data: bytes | str,
    output_path: Path,
    mime_type: str | None = None,
) -> float:
    """Save Gemini TTS audio payload (either full WAV or raw PCM) as a standard RIFF WAV file.

    Returns the audio duration in seconds.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    raw_bytes = base64.b64decode(audio_data) if isinstance(audio_data, str) else bytes(audio_data)

    if not raw_bytes:
        raise RuntimeError("Gemini TTS returned empty audio bytes.")

    # If the payload already has a RIFF/WAVE header, write it directly.
    if len(raw_bytes) >= 12 and raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WAVE":
        output_path.write_bytes(raw_bytes)
        return get_wav_duration(output_path)

    # Otherwise wrap raw PCM frames in a standard WAV container.
    sample_rate, channels, sample_width = parse_pcm_params(mime_type)
    frame_size = channels * sample_width
    if len(raw_bytes) % frame_size != 0:
        raw_bytes = raw_bytes[: len(raw_bytes) - (len(raw_bytes) % frame_size)]

    with wave.open(str(output_path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sample_width)
        wf.setframerate(sample_rate)
        wf.writeframes(raw_bytes)

    return get_wav_duration(output_path)


def get_wav_duration(wav_path: Path) -> float:
    """Return exact duration in seconds of a WAV file."""
    with wave.open(str(wav_path), "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
        if rate <= 0:
            return 0.0
        return frames / float(rate)


def concatenate_wav_files(
    wav_paths: list[Path],
    output_path: Path,
    pause_seconds: float = 1.0,
) -> float:
    """Concatenate multiple WAV files into a single WAV file with optional silence pauses.

    Returns total duration in seconds.
    """
    if not wav_paths:
        raise ValueError("Cannot concatenate an empty list of WAV files.")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with wave.open(str(wav_paths[0]), "rb") as first:
        nchannels = first.getnchannels()
        sampwidth = first.getsampwidth()
        framerate = first.getframerate()

    pause_frames = int(round(max(0.0, pause_seconds) * framerate))
    silence_bytes = b"\x00" * (pause_frames * nchannels * sampwidth)

    with wave.open(str(output_path), "wb") as out_wf:
        out_wf.setnchannels(nchannels)
        out_wf.setsampwidth(sampwidth)
        out_wf.setframerate(framerate)

        for idx, path in enumerate(wav_paths):
            with wave.open(str(path), "rb") as in_wf:
                if (
                    in_wf.getnchannels() != nchannels
                    or in_wf.getsampwidth() != sampwidth
                    or in_wf.getframerate() != framerate
                ):
                    raise ValueError(
                        f"WAV parameter mismatch in {path}: expected "
                        f"({nchannels}ch, {sampwidth}B, {framerate}Hz), got "
                        f"({in_wf.getnchannels()}ch, {in_wf.getsampwidth()}B, {in_wf.getframerate()}Hz)."
                    )
                out_wf.writeframes(in_wf.readframes(in_wf.getnframes()))

            if idx < len(wav_paths) - 1 and silence_bytes:
                out_wf.writeframes(silence_bytes)

    return get_wav_duration(output_path)


def split_text_for_tts(text: str, max_chars: int = MAX_CHARS_PER_TTS_CHUNK) -> list[str]:
    """Split long narration text on paragraph or sentence boundaries (including Devanagari '।')."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", cleaned) if p.strip()]
    chunks: list[str] = []
    current = ""

    def flush() -> None:
        nonlocal current
        if current.strip():
            chunks.append(current.strip())
            current = ""

    for para in paragraphs:
        if len(para) <= max_chars:
            candidate = f"{current}\n\n{para}".strip() if current else para
            if len(candidate) <= max_chars:
                current = candidate
            else:
                flush()
                current = para
            continue

        # Paragraph itself exceeds max_chars -> split on Devanagari danda (।) or sentence punctuation
        flush()
        sentences = re.split(r"(?<=[।.!?…])\s+", para)
        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue
            if len(sent) > max_chars:
                # Hard wrap on whitespace if a single sentence is unusually long
                words = sent.split()
                for w in words:
                    cand = f"{current} {w}".strip() if current else w
                    if len(cand) <= max_chars:
                        current = cand
                    else:
                        flush()
                        current = w
            else:
                cand = f"{current} {sent}".strip() if current else sent
                if len(cand) <= max_chars:
                    current = cand
                else:
                    flush()
                    current = sent

    flush()
    return chunks


def build_tts_prompt(
    transcript: str,
    system_instruction: str,
    *,
    story_name: str | None = None,
    include_story_name: bool = False,
) -> str:
    """Build a Gemini 3.1 Flash TTS director-style prompt.

    Dedicated Gemini TTS models expect style directions inline before a clear transcript
    delimiter rather than in a standalone system_instruction parameter.
    """
    spoken_text = transcript.strip()

    if include_story_name and story_name:
        title_clean = story_name.strip()
        if title_clean and not spoken_text.lower().startswith(title_clean.lower()):
            spoken_text = f"{title_clean}...\n\n{spoken_text}"

    return (
        "# DIRECTOR'S NOTES\n"
        f"{system_instruction.strip()}\n"
        "IMPORTANT: Do NOT read these director's notes or section headers aloud. "
        "Speak ONLY the Hindi transcript below verbatim, honoring all Devanagari punctuation "
        "and pausing dramatically after ellipses.\n\n"
        "#### TRANSCRIPT\n"
        f"{spoken_text}"
    )


def _is_rate_limit_error(exc: Exception) -> bool:
    code = getattr(exc, "code", None)
    if code == 429:
        return True
    msg = str(exc)
    return "429" in msg or "RESOURCE_EXHAUSTED" in msg


class GeminiTTSNarrator:
    """Synthesizes Hindi horror narration using Gemini TTS."""

    def __init__(
        self,
        *,
        model: str,
        system_instruction: str,
        api_key: str = "",
        client: genai.Client | None = None,
        voice_name: str = "Algenib",
        max_retries: int = 5,
        retry_backoff_seconds: float = 2.0,
        rate_limit_backoff_seconds: float = 15.0,
    ) -> None:
        if not model or not model.strip():
            raise ValueError("TTS_MODEL must be configured in .env.")
        if client is not None:
            self.client = client
        elif api_key:
            self.client = genai.Client(api_key=api_key)
        else:
            raise ValueError(
                "Either a configured genai.Client (Vertex AI service account) or GEMINI_API_KEY is required."
            )
        self.model = model
        self.voice_name = voice_name
        self.system_instruction = system_instruction
        self.max_retries = max_retries
        self.retry_backoff_seconds = retry_backoff_seconds
        self.rate_limit_backoff_seconds = rate_limit_backoff_seconds
        self.last_usage: RawCallUsage | None = None

    def _call_tts_api(self, prompt: str) -> tuple[bytes, str | None, RawCallUsage | None]:
        """Invoke Gemini TTS with retry and exponential backoff."""
        config = types.GenerateContentConfig(
            response_modalities=["AUDIO"],
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(
                        voice_name=self.voice_name,
                    )
                )
            ),
        )

        last_exc: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                response = self.client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                    config=config,
                )
                usage = extract_usage_metadata(response)
                candidates = getattr(response, "candidates", None) or []
                for candidate in candidates:
                    content = getattr(candidate, "content", None)
                    parts = getattr(content, "parts", None) or []
                    for part in parts:
                        inline_data = getattr(part, "inline_data", None)
                        if inline_data and inline_data.data:
                            return inline_data.data, getattr(inline_data, "mime_type", None), usage

                raise RuntimeError(
                    f"Gemini TTS ({self.model}) returned no audio parts in response."
                )
            except Exception as exc:
                last_exc = exc
                if attempt >= self.max_retries:
                    break
                if _is_rate_limit_error(exc):
                    delay = min(90.0, self.rate_limit_backoff_seconds * attempt)
                    logger.warning(
                        "TTS rate limited (429) on attempt %d/%d; cooling down %.1fs before retry...",
                        attempt,
                        self.max_retries,
                        delay,
                    )
                else:
                    delay = self.retry_backoff_seconds * (2 ** (attempt - 1))
                    logger.warning(
                        "TTS attempt %d/%d failed (%s); retrying in %.1fs...",
                        attempt,
                        self.max_retries,
                        exc,
                        delay,
                    )
                time.sleep(delay)

        raise RuntimeError(f"Gemini TTS failed after {self.max_retries} attempts: {last_exc}") from last_exc

    def synthesize_to_wav(
        self,
        text: str,
        output_path: Path,
        *,
        story_name: str | None = None,
        include_story_name: bool = False,
    ) -> float:
        """Synthesize narration text (auto-chunking if long) to a WAV file."""
        chunks = split_text_for_tts(text)
        if not chunks:
            raise ValueError("Cannot synthesize empty narration text.")

        if len(chunks) == 1:
            prompt = build_tts_prompt(
                chunks[0],
                self.system_instruction,
                story_name=story_name,
                include_story_name=include_story_name,
            )
            audio_bytes, mime_type, usage = self._call_tts_api(prompt)
            dur = save_audio_bytes_as_wav(audio_bytes, output_path, mime_type)
            self.last_usage = usage or estimate_tts_usage(prompt, dur)
            return dur

        # Long segment: synthesize chunk-by-chunk, summing usage across chunks
        temp_paths: list[Path] = []
        total_in = 0
        total_out = 0
        total_thoughts = 0
        total_all = 0
        peak_ctx = 0
        all_api = True
        try:
            for idx, chunk in enumerate(chunks, start=1):
                chunk_path = output_path.with_name(f"{output_path.stem}_part{idx:02d}.wav")
                prompt = build_tts_prompt(
                    chunk,
                    self.system_instruction,
                    story_name=story_name if idx == 1 else None,
                    include_story_name=(include_story_name and idx == 1),
                )
                audio_bytes, mime_type, usage = self._call_tts_api(prompt)
                chunk_dur = save_audio_bytes_as_wav(audio_bytes, chunk_path, mime_type)
                eff_usage = usage or estimate_tts_usage(prompt, chunk_dur)
                if eff_usage.usage_source != "api":
                    all_api = False
                total_in += eff_usage.input_tokens
                total_out += eff_usage.output_tokens
                total_thoughts += eff_usage.thoughts_tokens
                total_all += eff_usage.total_tokens
                peak_ctx = max(peak_ctx, eff_usage.peak_context_tokens)
                temp_paths.append(chunk_path)

            self.last_usage = RawCallUsage(
                input_tokens=total_in,
                output_tokens=total_out,
                thoughts_tokens=total_thoughts,
                total_tokens=total_all,
                peak_context_tokens=peak_ctx,
                usage_source="api" if all_api else "estimated",
            )
            return concatenate_wav_files(temp_paths, output_path, pause_seconds=0.35)
        finally:
            for p in temp_paths:
                if p.exists():
                    p.unlink()
