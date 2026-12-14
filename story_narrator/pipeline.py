"""End-to-end orchestration pipeline with parallel audio & image generation and usage telemetry."""

from __future__ import annotations

import json
import logging
import re
import threading
import time
import unicodedata
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from story_narrator.auth import create_genai_client
from story_narrator.checkpoint import CheckpointManager
from story_narrator.config import Settings, get_settings
from story_narrator.dashboard import write_run_dashboard
from story_narrator.images import (
    GeminiImageGenerator,
    ImageBackend,
    ReferenceSceneImage,
    select_reference_images,
)
from story_narrator.models import (
    GenerationOptions,
    PipelineResult,
    SceneAssetResult,
    StoryScript,
    TimingStats,
    TokenUsageEntry,
)
from story_narrator.parser import parse_story_script
from story_narrator.tts import (
    GeminiTTSNarrator,
    TTSBackend,
    concatenate_wav_files,
    get_wav_duration,
)
from story_narrator.usage import (
    RawCallUsage,
    build_usage_summary,
    estimate_call_cost_usd,
    estimate_image_usage,
    estimate_tts_usage,
    fetch_usd_to_inr_rate,
    get_context_window_limit,
    raw_usage_from_checkpoint,
)
from story_narrator.video import SFXTrack, VideoSegment, stitch_video

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

_UNSAFE_PATH_CHARS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')
_WHITESPACE_RE = re.compile(r"\s+")
_MULTI_UNDERSCORE_RE = re.compile(r"_+")


def sanitize_story_name(story_name: str, max_len: int = 80) -> str:
    """Create a filesystem-safe slug from an English or Hindi story name."""
    normalized = unicodedata.normalize("NFC", story_name.strip())
    cleaned = _UNSAFE_PATH_CHARS_RE.sub("_", normalized)
    cleaned = _WHITESPACE_RE.sub("_", cleaned)
    cleaned = _MULTI_UNDERSCORE_RE.sub("_", cleaned).strip("._")
    if not cleaned:
        cleaned = "story"
    return cleaned[:max_len].rstrip("._") or "story"


def build_output_dir(
    base_dir: Path,
    story_name: str,
    now: datetime | None = None,
) -> Path:
    """Return output/[storyname_date] path (e.g. output/Andheri_Haveli_2026-12-13)."""
    dt = now or datetime.now()
    date_str = dt.strftime("%Y-%m-%d")
    slug = sanitize_story_name(story_name)
    return base_dir / f"{slug}_{date_str}"


def resolve_story_asset_dir(
    base_dir: Path,
    story_name: str,
    now: datetime | None = None,
) -> Path:
    """Search base_dir for an existing subfolder matching story_name, else return [storyname_date].

    Normalizes folder names with NFC so Devanagari titles match reliably on macOS APFS/HFS+.
    """
    slug = sanitize_story_name(story_name)
    default_dir = build_output_dir(base_dir, story_name, now=now)

    if base_dir.is_dir():
        matches: list[Path] = []
        prefix = f"{slug}_"
        for child in base_dir.iterdir():
            if not child.is_dir():
                continue
            norm_name = unicodedata.normalize("NFC", child.name)
            if norm_name == slug or norm_name.startswith(prefix):
                matches.append(child)

        if matches:
            def _rank(p: Path) -> tuple[int, str, float]:
                has_files = 1 if (any(p.glob("*.png")) or any(p.glob("audio/*.wav"))) else 0
                return (has_files, unicodedata.normalize("NFC", p.name), p.stat().st_mtime)

            matches.sort(key=_rank, reverse=True)
            chosen = matches[0]
            logger.info("Using existing story folder for '%s': %s", story_name, chosen)
            return chosen

    return default_dir


def _is_nonempty_image(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def _is_valid_wav(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size <= 44:
        return False
    try:
        return get_wav_duration(path) > 0
    except Exception:
        return False


def _find_optional_sfx_file(sfx_dir: Path | None, scene_number: int) -> Path | None:
    """Look for optional local SFX file matching scene_01.wav / scene_1.mp3 etc."""
    if not sfx_dir or not sfx_dir.is_dir():
        return None
    candidates = [
        f"scene_{scene_number:02d}",
        f"scene_{scene_number}",
        f"sfx_{scene_number:02d}",
        f"sfx_{scene_number}",
    ]
    extensions = (".wav", ".mp3", ".m4a", ".ogg", ".flac")
    for stem in candidates:
        for ext in extensions:
            path = sfx_dir / f"{stem}{ext}"
            if path.is_file():
                return path
    return None


@dataclass
class _AudioTrackOutput:
    narration_wav_path: Path
    total_audio_duration: float
    scene_audio_paths: dict[int, Path | None]
    scene_audio_durations: dict[int, float | None]
    ending_audio_path: Path | None
    ending_audio_duration: float | None
    usage_entries: list[TokenUsageEntry]
    wall_sec: float


@dataclass
class _ImageTrackOutput:
    scene_image_paths: dict[int, Path]
    scene_reference_map: dict[int, list[int]]
    ending_image_path: Path | None
    end_screen_path: Path | None
    thumbnail_path: Path | None
    usage_entries: list[TokenUsageEntry]
    wall_sec: float


def _make_usage_entry(
    *,
    stage_id: str,
    stage_label: str,
    stage_order: int,
    modality: str,
    model: str,
    raw_usage: RawCallUsage,
    latency_sec: float,
    reference_images_count: int = 0,
    reference_scene_numbers: list[int] | None = None,
) -> TokenUsageEntry:
    mod = "audio" if modality == "audio" else "image"
    cost = estimate_call_cost_usd(
        model=model,
        modality=mod,
        input_tokens=raw_usage.input_tokens,
        output_tokens=raw_usage.output_tokens,
    )
    return TokenUsageEntry(
        stage_id=stage_id,
        stage_label=stage_label,
        stage_order=stage_order,
        modality=mod,
        model=model,
        input_tokens=raw_usage.input_tokens,
        output_tokens=raw_usage.output_tokens,
        thoughts_tokens=raw_usage.thoughts_tokens,
        total_tokens=raw_usage.total_tokens,
        context_window_tokens=raw_usage.peak_context_tokens or raw_usage.input_tokens,
        context_window_limit=get_context_window_limit(model, mod),
        reference_images_count=reference_images_count,
        reference_scene_numbers=list(reference_scene_numbers or []),
        latency_sec=round(latency_sec, 3),
        estimated_cost_usd=cost,
        usage_source=raw_usage.usage_source,
        is_cached=(raw_usage.usage_source == "cached"),
        prior_run_usage_source=raw_usage.prior_run_usage_source,
    )


def _cached_usage_or_estimate(
    ckpt_rec: dict | None,
    fallback_estimator: Callable[[], RawCallUsage],
) -> RawCallUsage:
    """Restore prior-run tokens from checkpoint; if pre-checkpoint file, estimate prior-run tokens."""
    restored = raw_usage_from_checkpoint((ckpt_rec or {}).get("usage"))
    if restored is not None:
        return restored
    est = fallback_estimator()
    return RawCallUsage(
        input_tokens=est.input_tokens,
        output_tokens=est.output_tokens,
        thoughts_tokens=est.thoughts_tokens,
        total_tokens=est.total_tokens,
        peak_context_tokens=est.peak_context_tokens,
        usage_source="cached",
        prior_run_usage_source="estimated",
    )


class StoryNarratorPipeline:
    """Orchestrates parsing, parallel TTS & image generation, video stitching, and usage dashboard."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        tts_backend: TTSBackend | None = None,
        image_backend: ImageBackend | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._tts_backend = tts_backend
        self._image_backend = image_backend

    def _seed_cached_usage_from_checkpoint(
        self,
        checkpoint: CheckpointManager,
        *,
        regenerate_audio: bool,
        regenerate_images: bool,
    ) -> list[TokenUsageEntry]:
        """Pre-load completed stages from a prior unfinished run so resumed dashboards keep telemetry immediately."""
        seeded: list[TokenUsageEntry] = []

        def _append_from_bucket(bucket: dict, *, min_size: int) -> None:
            for rec in bucket.values():
                if not isinstance(rec, dict):
                    continue
                path_raw = rec.get("path")
                usage_raw = rec.get("usage")
                if not path_raw or not isinstance(usage_raw, dict):
                    continue
                path_obj = Path(path_raw)
                if not path_obj.is_file() or path_obj.stat().st_size <= min_size:
                    continue
                try:
                    entry = TokenUsageEntry.model_validate(usage_raw)
                except Exception:
                    continue
                prior_src = entry.prior_run_usage_source or (
                    "api" if entry.usage_source == "api" else "estimated"
                )
                seeded.append(
                    entry.model_copy(
                        update={
                            "is_cached": True,
                            "usage_source": "cached",
                            "prior_run_usage_source": prior_src,
                            "latency_sec": 0.0,
                        }
                    )
                )

        if not regenerate_audio:
            _append_from_bucket(checkpoint.state.get("completed_audio") or {}, min_size=44)
        if not regenerate_images:
            _append_from_bucket(checkpoint.state.get("completed_images") or {}, min_size=0)
        return seeded

    def _get_tts_backend(
        self,
        *,
        model: str,
        voice: str,
        system_instruction: str,
    ) -> TTSBackend:
        if self._tts_backend is not None:
            return self._tts_backend
        return GeminiTTSNarrator(
            client=create_genai_client(self.settings),
            model=model,
            voice_name=voice,
            system_instruction=system_instruction,
            max_retries=self.settings.max_retries,
            retry_backoff_seconds=self.settings.retry_backoff_seconds,
            rate_limit_backoff_seconds=self.settings.rate_limit_backoff_seconds,
        )

    def _get_image_backend(
        self,
        *,
        model: str,
        image_size: str,
    ) -> ImageBackend:
        if self._image_backend is not None:
            return self._image_backend
        return GeminiImageGenerator(
            client=create_genai_client(self.settings),
            model=model,
            image_size=image_size,
            max_retries=self.settings.max_retries,
            retry_backoff_seconds=self.settings.retry_backoff_seconds,
            rate_limit_backoff_seconds=self.settings.rate_limit_backoff_seconds,
        )

    def _run_audio_track(
        self,
        *,
        script: StoryScript,
        tts_factory: Callable[[], TTSBackend],
        tts_model: str,
        system_instruction: str,
        audio_dir: Path,
        narration_wav_path: Path,
        pause_sec: float,
        single_pass_tts: bool,
        regenerate_audio: bool,
        checkpoint: CheckpointManager | None,
        report: Callable[[str], None],
        on_usage: Callable[[TokenUsageEntry], None] | None = None,
    ) -> _AudioTrackOutput:
        t0 = time.perf_counter()
        report("generating_narration")
        tts_instance: TTSBackend | None = None

        def get_tts() -> TTSBackend:
            nonlocal tts_instance
            if tts_instance is None:
                tts_instance = tts_factory()
            return tts_instance

        scene_audio_paths: dict[int, Path | None] = {}
        scene_audio_durations: dict[int, float | None] = {}
        ending_audio_path: Path | None = None
        ending_audio_duration: float | None = None
        usage_entries: list[TokenUsageEntry] = []

        if single_pass_tts:
            parts = [s.narration for s in script.scenes if s.narration.strip()]
            if script.ending and script.ending.narration.strip():
                parts.append(script.ending.narration.strip())
            full_text = "\n\n".join(parts)
            call_t0 = time.perf_counter()
            tts = get_tts()
            total_audio_duration = tts.synthesize_to_wav(
                full_text,
                narration_wav_path,
                story_name=script.story_name,
                include_story_name=True,
            )
            call_sec = time.perf_counter() - call_t0
            raw = getattr(tts, "last_usage", None) or estimate_tts_usage(
                f"{system_instruction}\n{script.story_name}\n{full_text}",
                total_audio_duration,
            )
            entry = _make_usage_entry(
                stage_id="full_narration",
                stage_label="Full Narration",
                stage_order=1,
                modality="audio",
                model=tts_model,
                raw_usage=raw,
                latency_sec=call_sec,
            )
            usage_entries.append(entry)
            if on_usage:
                on_usage(entry)
        else:
            wav_sequence: list[Path] = []
            story_name_spoken = False

            for scene in script.scenes:
                if not scene.narration.strip():
                    scene_audio_paths[scene.number] = None
                    scene_audio_durations[scene.number] = 0.0
                    continue

                wav_path = audio_dir / f"scene_{scene.number:02d}.wav"
                stage_id = f"scene_{scene.number:02d}"
                ckpt_rec = checkpoint.get_completed_audio(stage_id) if (checkpoint and not regenerate_audio) else None
                cached_wav = Path(ckpt_rec["path"]) if (ckpt_rec and ckpt_rec.get("path")) else wav_path
                if not regenerate_audio and _is_valid_wav(cached_wav):
                    wav_path = cached_wav
                    report(f"reusing_audio_{stage_id}")
                    dur = get_wav_duration(wav_path)
                    call_sec = 0.0
                    raw = _cached_usage_or_estimate(
                        ckpt_rec,
                        lambda s_nar=scene.narration, d=dur: estimate_tts_usage(
                            f"{system_instruction}\n{s_nar}", d
                        ),
                    )
                else:
                    report(f"narrating_{stage_id}")
                    call_t0 = time.perf_counter()
                    tts = get_tts()
                    dur = tts.synthesize_to_wav(
                        scene.narration,
                        wav_path,
                        story_name=script.story_name,
                        include_story_name=not story_name_spoken,
                    )
                    call_sec = time.perf_counter() - call_t0
                    raw = getattr(tts, "last_usage", None) or estimate_tts_usage(
                        f"{system_instruction}\n{scene.narration}",
                        dur,
                    )
                entry = _make_usage_entry(
                    stage_id=stage_id,
                    stage_label=f"Scene {scene.number}",
                    stage_order=scene.number,
                    modality="audio",
                    model=tts_model,
                    raw_usage=raw,
                    latency_sec=call_sec,
                )
                usage_entries.append(entry)
                if checkpoint is not None:
                    checkpoint.mark_audio_done(
                        stage_id,
                        wav_path,
                        dur,
                        usage_dict=entry.model_dump(mode="json") if raw.usage_source != "cached" else (ckpt_rec or {}).get("usage"),
                    )
                if on_usage:
                    on_usage(entry)
                story_name_spoken = True
                scene_audio_paths[scene.number] = wav_path
                scene_audio_durations[scene.number] = dur
                wav_sequence.append(wav_path)

            if script.ending and script.ending.narration.strip():
                ending_audio_path = audio_dir / "ending.wav"
                ckpt_end = checkpoint.get_completed_audio("ending_narration") if (checkpoint and not regenerate_audio) else None
                cached_end = Path(ckpt_end["path"]) if (ckpt_end and ckpt_end.get("path")) else ending_audio_path
                if not regenerate_audio and _is_valid_wav(cached_end):
                    ending_audio_path = cached_end
                    report("reusing_audio_ending")
                    ending_audio_duration = get_wav_duration(ending_audio_path)
                    call_sec = 0.0
                    raw = _cached_usage_or_estimate(
                        ckpt_end,
                        lambda d=ending_audio_duration: estimate_tts_usage(
                            f"{system_instruction}\n{script.ending.narration}", d
                        ),
                    )
                else:
                    report("narrating_ending")
                    call_t0 = time.perf_counter()
                    tts = get_tts()
                    ending_audio_duration = tts.synthesize_to_wav(
                        script.ending.narration,
                        ending_audio_path,
                        story_name=script.story_name,
                        include_story_name=not story_name_spoken,
                    )
                    call_sec = time.perf_counter() - call_t0
                    raw = getattr(tts, "last_usage", None) or estimate_tts_usage(
                        f"{system_instruction}\n{script.ending.narration}",
                        ending_audio_duration,
                    )
                entry = _make_usage_entry(
                    stage_id="ending_narration",
                    stage_label="Ending Narration",
                    stage_order=len(script.scenes) + 1,
                    modality="audio",
                    model=tts_model,
                    raw_usage=raw,
                    latency_sec=call_sec,
                )
                usage_entries.append(entry)
                if checkpoint is not None:
                    checkpoint.mark_audio_done(
                        "ending_narration",
                        ending_audio_path,
                        ending_audio_duration,
                        usage_dict=entry.model_dump(mode="json") if raw.usage_source != "cached" else (ckpt_end or {}).get("usage"),
                    )
                if on_usage:
                    on_usage(entry)
                story_name_spoken = True
                wav_sequence.append(ending_audio_path)

            if not wav_sequence:
                raise ValueError("Script contains no narration text in any scene or ending.")

            total_audio_duration = concatenate_wav_files(
                wav_sequence,
                narration_wav_path,
                pause_seconds=pause_sec,
            )

        return _AudioTrackOutput(
            narration_wav_path=narration_wav_path,
            total_audio_duration=total_audio_duration,
            scene_audio_paths=scene_audio_paths,
            scene_audio_durations=scene_audio_durations,
            ending_audio_path=ending_audio_path,
            ending_audio_duration=ending_audio_duration,
            usage_entries=usage_entries,
            wall_sec=time.perf_counter() - t0,
        )

    def _run_image_track(
        self,
        *,
        script: StoryScript,
        img_gen_factory: Callable[[], ImageBackend],
        image_model: str,
        image_size: str,
        image_context_window: int,
        images_dir: Path,
        thumbnails_dir: Path,
        dimensions: tuple[int, int],
        enable_end_screen: bool,
        end_screen_template: Path | None,
        enable_thumbnail: bool,
        thumbnail_template: Path | None,
        regenerate_images: bool,
        image_call_delay_seconds: float,
        checkpoint: CheckpointManager | None,
        report: Callable[[str], None],
        on_usage: Callable[[TokenUsageEntry], None] | None = None,
    ) -> _ImageTrackOutput:
        t0 = time.perf_counter()
        report("generating_images")
        img_gen_instance: ImageBackend | None = None

        def get_img_gen() -> ImageBackend:
            nonlocal img_gen_instance
            if img_gen_instance is None:
                img_gen_instance = img_gen_factory()
            return img_gen_instance

        scene_image_paths: dict[int, Path] = {}
        scene_reference_map: dict[int, list[int]] = {}
        generated_refs: list[ReferenceSceneImage] = []
        usage_entries: list[TokenUsageEntry] = []
        story_visual_guidance = script.thumbnail.scene_guidance if script.thumbnail else ""
        live_image_calls = 0

        def pace_before_api_call() -> None:
            nonlocal live_image_calls
            if live_image_calls > 0 and image_call_delay_seconds > 0:
                logger.info(
                    "Pacing image API calls: waiting %.1fs to stay under Vertex AI RPM limits...",
                    image_call_delay_seconds,
                )
                time.sleep(image_call_delay_seconds)
            live_image_calls += 1

        for scene in script.scenes:
            stage_id = f"scene_{scene.number:02d}"
            img_path = images_dir / f"{stage_id}.png"
            ckpt_img = checkpoint.get_completed_image(stage_id) if (checkpoint and not regenerate_images) else None
            cached_img = Path(ckpt_img["path"]) if (ckpt_img and ckpt_img.get("path")) else img_path
            refs_for_scene = select_reference_images(generated_refs, image_context_window)
            ref_nums = [r.scene_number for r in refs_for_scene]
            scene_reference_map[scene.number] = ref_nums

            if not regenerate_images and _is_nonempty_image(cached_img):
                img_path = cached_img
                report(f"reusing_image_{stage_id}")
                raw = _cached_usage_or_estimate(
                    ckpt_img,
                    lambda vp=scene.visual_prompt, rc=len(refs_for_scene): estimate_image_usage(
                        f"{vp}\n{story_visual_guidance}",
                        image_size=image_size,
                        reference_images_count=rc,
                    ),
                )
                call_sec = 0.0
            else:
                pace_before_api_call()
                report(f"generating_image_{stage_id}")
                call_t0 = time.perf_counter()
                img_gen = get_img_gen()
                img_gen.generate_scene_image(
                    scene.visual_prompt,
                    img_path,
                    story_name=script.story_name,
                    scene_number=scene.number,
                    scene_title=scene.title,
                    target_dimensions=dimensions,
                    previous_images=refs_for_scene,
                    story_visual_guidance=story_visual_guidance,
                )
                call_sec = time.perf_counter() - call_t0
                raw = getattr(img_gen, "last_usage", None) or estimate_image_usage(
                    f"{scene.visual_prompt}\n{story_visual_guidance}",
                    image_size=image_size,
                    reference_images_count=len(refs_for_scene),
                )

            entry = _make_usage_entry(
                stage_id=stage_id,
                stage_label=f"Scene {scene.number}",
                stage_order=scene.number,
                modality="image",
                model=image_model,
                raw_usage=raw,
                latency_sec=call_sec,
                reference_images_count=len(refs_for_scene),
                reference_scene_numbers=ref_nums,
            )
            usage_entries.append(entry)
            if checkpoint is not None:
                checkpoint.mark_image_done(
                    stage_id,
                    img_path,
                    usage_dict=entry.model_dump(mode="json") if raw.usage_source != "cached" else (ckpt_img or {}).get("usage"),
                )
            if on_usage:
                on_usage(entry)

            scene_image_paths[scene.number] = img_path
            generated_refs.append(
                ReferenceSceneImage(
                    scene_number=scene.number,
                    scene_title=scene.title,
                    visual_prompt=scene.visual_prompt,
                    image_path=img_path,
                )
            )

        ending_image_path: Path | None = None
        if script.ending and script.ending.visual_prompt.strip():
            ending_image_path = images_dir / "ending.png"
            ckpt_end_img = checkpoint.get_completed_image("ending_narration") if (checkpoint and not regenerate_images) else None
            cached_end_img = Path(ckpt_end_img["path"]) if (ckpt_end_img and ckpt_end_img.get("path")) else ending_image_path
            ending_refs = select_reference_images(generated_refs, image_context_window)
            if not regenerate_images and _is_nonempty_image(cached_end_img):
                ending_image_path = cached_end_img
                report("reusing_image_ending")
                raw = _cached_usage_or_estimate(
                    ckpt_end_img,
                    lambda rc=len(ending_refs): estimate_image_usage(
                        script.ending.visual_prompt,
                        image_size=image_size,
                        reference_images_count=rc,
                    ),
                )
                call_sec = 0.0
            else:
                pace_before_api_call()
                report("generating_image_ending")
                call_t0 = time.perf_counter()
                img_gen = get_img_gen()
                img_gen.generate_scene_image(
                    script.ending.visual_prompt,
                    ending_image_path,
                    story_name=script.story_name,
                    scene_number=len(script.scenes) + 1,
                    scene_title="Ending",
                    target_dimensions=dimensions,
                    previous_images=ending_refs,
                    story_visual_guidance=story_visual_guidance,
                )
                call_sec = time.perf_counter() - call_t0
                raw = getattr(img_gen, "last_usage", None) or estimate_image_usage(
                    script.ending.visual_prompt,
                    image_size=image_size,
                    reference_images_count=len(ending_refs),
                )
            entry = _make_usage_entry(
                stage_id="ending_narration",
                stage_label="Ending Narration",
                stage_order=len(script.scenes) + 1,
                modality="image",
                model=image_model,
                raw_usage=raw,
                latency_sec=call_sec,
                reference_images_count=len(ending_refs),
                reference_scene_numbers=[r.scene_number for r in ending_refs],
            )
            usage_entries.append(entry)
            if checkpoint is not None:
                checkpoint.mark_image_done(
                    "ending_narration",
                    ending_image_path,
                    usage_dict=entry.model_dump(mode="json") if raw.usage_source != "cached" else (ckpt_end_img or {}).get("usage"),
                )
            if on_usage:
                on_usage(entry)

        end_screen_path: Path | None = None
        if enable_end_screen:
            end_screen_path = images_dir / "end_screen.png"
            ckpt_es = checkpoint.get_completed_image("end_screen") if (checkpoint and not regenerate_images) else None
            cached_es = Path(ckpt_es["path"]) if (ckpt_es and ckpt_es.get("path")) else end_screen_path
            es_refs = select_reference_images(generated_refs, window=2)
            es_ref_count = len(es_refs) + (1 if end_screen_template else 0)
            if not regenerate_images and _is_nonempty_image(cached_es):
                end_screen_path = cached_es
                report("reusing_end_screen")
                raw = _cached_usage_or_estimate(
                    ckpt_es,
                    lambda rc=es_ref_count: estimate_image_usage(
                        f"End screen for {script.story_name}",
                        image_size=image_size,
                        reference_images_count=rc,
                    ),
                )
                call_sec = 0.0
            else:
                pace_before_api_call()
                report("generating_end_screen")
                call_t0 = time.perf_counter()
                img_gen = get_img_gen()
                img_gen.generate_end_screen(
                    script.story_name,
                    end_screen_path,
                    reference_template_path=end_screen_template,
                    story_scene_images=generated_refs,
                    target_dimensions=dimensions,
                )
                call_sec = time.perf_counter() - call_t0
                raw = getattr(img_gen, "last_usage", None) or estimate_image_usage(
                    f"End screen for {script.story_name}",
                    image_size=image_size,
                    reference_images_count=es_ref_count,
                )
            entry = _make_usage_entry(
                stage_id="end_screen",
                stage_label="End Screen",
                stage_order=len(script.scenes) + 2,
                modality="image",
                model=image_model,
                raw_usage=raw,
                latency_sec=call_sec,
                reference_images_count=es_ref_count,
                reference_scene_numbers=[r.scene_number for r in es_refs],
            )
            usage_entries.append(entry)
            if checkpoint is not None:
                checkpoint.mark_image_done(
                    "end_screen",
                    end_screen_path,
                    usage_dict=entry.model_dump(mode="json") if raw.usage_source != "cached" else (ckpt_es or {}).get("usage"),
                )
            if on_usage:
                on_usage(entry)

        thumbnail_path: Path | None = None
        if enable_thumbnail:
            thumbnail_path = thumbnails_dir / "thumbnail.png"
            ckpt_th = checkpoint.get_completed_image("thumbnail") if (checkpoint and not regenerate_images) else None
            cached_th = Path(ckpt_th["path"]) if (ckpt_th and ckpt_th.get("path")) else thumbnail_path
            th_refs = select_reference_images(generated_refs, window=3)
            th_ref_count = len(th_refs) + (1 if thumbnail_template else 0)
            if not regenerate_images and _is_nonempty_image(cached_th):
                thumbnail_path = cached_th
                report("reusing_thumbnail")
                thumb_desc_cached = script.thumbnail.raw_instructions if script.thumbnail else script.story_name
                raw = _cached_usage_or_estimate(
                    ckpt_th,
                    lambda td=thumb_desc_cached, rc=th_ref_count: estimate_image_usage(
                        td,
                        image_size=image_size,
                        reference_images_count=rc,
                    ),
                )
                call_sec = 0.0
            else:
                pace_before_api_call()
                report("generating_thumbnail")
                call_t0 = time.perf_counter()
                img_gen = get_img_gen()
                img_gen.generate_thumbnail(
                    script.story_name,
                    thumbnail_path,
                    thumbnail_spec=script.thumbnail,
                    reference_template_path=thumbnail_template,
                    story_scene_images=generated_refs,
                    target_dimensions=dimensions,
                )
                call_sec = time.perf_counter() - call_t0
                thumb_desc = script.thumbnail.raw_instructions if script.thumbnail else script.story_name
                raw = getattr(img_gen, "last_usage", None) or estimate_image_usage(
                    thumb_desc,
                    image_size=image_size,
                    reference_images_count=th_ref_count,
                )
            entry = _make_usage_entry(
                stage_id="thumbnail",
                stage_label="Thumbnail",
                stage_order=len(script.scenes) + 3,
                modality="image",
                model=image_model,
                raw_usage=raw,
                latency_sec=call_sec,
                reference_images_count=th_ref_count,
                reference_scene_numbers=[r.scene_number for r in th_refs],
            )
            usage_entries.append(entry)
            if checkpoint is not None:
                checkpoint.mark_image_done(
                    "thumbnail",
                    thumbnail_path,
                    usage_dict=entry.model_dump(mode="json") if raw.usage_source != "cached" else (ckpt_th or {}).get("usage"),
                )
            if on_usage:
                on_usage(entry)

        return _ImageTrackOutput(
            scene_image_paths=scene_image_paths,
            scene_reference_map=scene_reference_map,
            ending_image_path=ending_image_path,
            end_screen_path=end_screen_path,
            thumbnail_path=thumbnail_path,
            usage_entries=usage_entries,
            wall_sec=time.perf_counter() - t0,
        )

    def run(
        self,
        story_text: str,
        options: GenerationOptions | None = None,
        *,
        progress_callback: Callable[[str], None] | None = None,
        now: datetime | None = None,
    ) -> PipelineResult:
        """Execute the complete pipeline and write outputs + dashboard under output/[storyname_date]."""
        pipeline_t0 = time.perf_counter()
        opts = options or GenerationOptions()
        ts = now or datetime.now()

        def report(stage: str) -> None:
            logger.info("Pipeline stage: %s", stage)
            if progress_callback:
                progress_callback(stage)

        # 1. Parse story script
        report("parsing_script")
        script: StoryScript = parse_story_script(story_text)

        tts_model = (opts.tts_model or self.settings.tts_model).strip()
        tts_voice = opts.tts_voice or self.settings.tts_voice
        system_instruction = opts.system_instruction or self.settings.system_instruction
        image_model = (opts.image_model or self.settings.image_model).strip()
        if not tts_model:
            raise ValueError("TTS_MODEL is not configured. Please set TTS_MODEL in your .env file.")
        if not image_model:
            raise ValueError("IMAGE_MODEL is not configured. Please set IMAGE_MODEL in your .env file.")
        image_size = opts.image_size or self.settings.image_size
        image_context_window = (
            opts.image_context_window
            if opts.image_context_window is not None
            else self.settings.image_context_window
        )
        video_resolution = opts.video_resolution or self.settings.video_resolution
        video_fps = opts.video_fps if opts.video_fps is not None else self.settings.video_fps
        crossfade_sec = (
            opts.video_crossfade_seconds
            if opts.video_crossfade_seconds is not None
            else self.settings.video_crossfade_seconds
        )
        pause_sec = (
            opts.inter_scene_pause_seconds
            if opts.inter_scene_pause_seconds is not None
            else self.settings.inter_scene_pause_seconds
        )
        sync_mode = opts.sync_mode or self.settings.sync_mode
        parallel_enabled = (
            opts.parallel_generation
            if opts.parallel_generation is not None
            else self.settings.parallel_generation
        )
        regenerate_images = (
            opts.regenerate_images
            if opts.regenerate_images is not None
            else self.settings.regenerate_images
        )
        regenerate_audio = (
            opts.regenerate_audio
            if opts.regenerate_audio is not None
            else self.settings.regenerate_audio
        )
        # Skip pacing delay when an offline/fake backend is injected directly
        image_call_delay = 0.0 if self._image_backend is not None else self.settings.image_call_delay_seconds
        base_dir = Path(opts.output_base_dir) if opts.output_base_dir else self.settings.output_base_dir
        images_base_dir = (
            Path(opts.images_output_dir) if opts.images_output_dir else self.settings.images_output_dir
        )
        thumbnails_base_dir = (
            Path(opts.thumbnails_output_dir)
            if opts.thumbnails_output_dir
            else self.settings.thumbnails_output_dir
        )
        enable_end_screen = (
            opts.enable_end_screen
            if opts.enable_end_screen is not None
            else self.settings.enable_end_screen
        )
        end_screen_duration = (
            opts.end_screen_duration_seconds
            if opts.end_screen_duration_seconds is not None
            else self.settings.end_screen_duration_seconds
        )
        raw_template_path = (
            Path(opts.end_screen_template_path)
            if opts.end_screen_template_path
            else self.settings.end_screen_template_path
        )
        end_screen_template: Path | None = None
        if raw_template_path.is_file():
            end_screen_template = raw_template_path
        elif (PROJECT_ROOT / raw_template_path).is_file():
            end_screen_template = PROJECT_ROOT / raw_template_path

        enable_thumbnail = (
            opts.enable_thumbnail
            if opts.enable_thumbnail is not None
            else self.settings.enable_thumbnail
        )
        raw_thumb_template = (
            Path(opts.thumbnail_template_path)
            if opts.thumbnail_template_path
            else self.settings.thumbnail_template_path
        )
        thumbnail_template: Path | None = None
        if raw_thumb_template.is_file():
            thumbnail_template = raw_thumb_template
        elif (PROJECT_ROOT / raw_thumb_template).is_file():
            thumbnail_template = PROJECT_ROOT / raw_thumb_template

        dimensions = self.settings.get_video_dimensions(video_resolution)

        # Initialize persistent per-story checkpoint under logging/<story_slug>_checkpoint.json
        checkpoint = CheckpointManager(self.settings.logging_dir, script.story_name)
        if opts.reset_checkpoint:
            checkpoint.reset()
            regenerate_images = True
            regenerate_audio = True

        # Resolve story folders: reuse checkpoint's recorded dirs first, else search by story name
        output_dir = checkpoint.get_saved_dir("output_dir") or resolve_story_asset_dir(
            base_dir, script.story_name, now=ts
        )
        images_dir = checkpoint.get_saved_dir("images_dir") or resolve_story_asset_dir(
            images_base_dir, script.story_name, now=ts
        )
        thumbnails_dir = checkpoint.get_saved_dir("thumbnails_dir") or resolve_story_asset_dir(
            thumbnails_base_dir, script.story_name, now=ts
        )
        audio_dir = output_dir / "audio"
        images_dir.mkdir(parents=True, exist_ok=True)
        audio_dir.mkdir(parents=True, exist_ok=True)
        if enable_thumbnail:
            thumbnails_dir.mkdir(parents=True, exist_ok=True)

        checkpoint.start_run(
            output_dir=output_dir,
            images_dir=images_dir,
            thumbnails_dir=thumbnails_dir,
        )
        logger.info("Checkpoint file: %s", checkpoint.checkpoint_path.resolve())

        (output_dir / "script.txt").write_text(story_text, encoding="utf-8")

        def tts_factory() -> TTSBackend:
            return self._get_tts_backend(
                model=tts_model,
                voice=tts_voice,
                system_instruction=system_instruction,
            )

        def img_gen_factory() -> ImageBackend:
            return self._get_image_backend(
                model=image_model,
                image_size=image_size,
            )

        narration_wav_path = output_dir / "narration.wav"
        manifest_path = output_dir / "manifest.json"
        usd_to_inr_rate, fx_source = fetch_usd_to_inr_rate()
        live_lock = threading.Lock()
        live_entries: list[TokenUsageEntry] = self._seed_cached_usage_from_checkpoint(
            checkpoint,
            regenerate_audio=regenerate_audio,
            regenerate_images=regenerate_images,
        )

        def flush_live_manifest(
            stage_name: str,
            *,
            run_status: str = "running",
            llm_status: str = "RUNNING",
            write_static_dashboard: bool = False,
        ) -> None:
            with live_lock:
                live_usage = build_usage_summary(
                    entries=list(live_entries),
                    timing=TimingStats(
                        parallel_enabled=parallel_enabled,
                        total_wall_sec=round(time.perf_counter() - pipeline_t0, 3),
                    ),
                    usd_to_inr_rate=usd_to_inr_rate,
                    fx_source=fx_source,
                )
                live_result_dict = {
                    "story_name": script.story_name,
                    "output_dir": str(output_dir.resolve()),
                    "images_dir": str(images_dir.resolve()),
                    "video_resolution": f"{video_resolution} ({dimensions[0]}x{dimensions[1]})",
                    "sync_mode": sync_mode,
                    "tts_model": tts_model,
                    "tts_voice": tts_voice,
                    "image_model": image_model,
                    "created_at": ts.isoformat(),
                    "usage": live_usage.model_dump(mode="json"),
                }
                live_payload = {
                    "status": run_status,
                    "llm_status": llm_status,
                    "llm_calls_ended": (llm_status == "ENDED"),
                    "current_stage": stage_name,
                    "usd_to_inr_rate": usd_to_inr_rate,
                    "fx_source": fx_source,
                    "result": live_result_dict,
                }
                tmp_manifest = manifest_path.with_suffix(".json.tmp")
                tmp_manifest.write_text(
                    json.dumps(live_payload, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                tmp_manifest.replace(manifest_path)
                if write_static_dashboard:
                    write_run_dashboard(
                        output_dir,
                        live_result_dict,
                        status=run_status,
                        llm_status=llm_status,
                        current_stage=stage_name,
                    )

        def record_live_usage(entry: TokenUsageEntry) -> None:
            with live_lock:
                for idx, existing in enumerate(live_entries):
                    if existing.modality == entry.modality and existing.stage_id == entry.stage_id:
                        live_entries[idx] = entry
                        break
                else:
                    live_entries.append(entry)
            flush_live_manifest(f"completed_{entry.modality}_{entry.stage_id}", llm_status="RUNNING")

        initial_stage = "resuming_generation" if live_entries else "starting_generation"
        flush_live_manifest(initial_stage, llm_status="RUNNING")

        # 2 & 3. Run Audio Generation and Image Generation in parallel (or sequentially if disabled)
        audio_kwargs = dict(
            script=script,
            tts_factory=tts_factory,
            tts_model=tts_model,
            system_instruction=system_instruction,
            audio_dir=audio_dir,
            narration_wav_path=narration_wav_path,
            pause_sec=pause_sec,
            single_pass_tts=opts.single_pass_tts,
            regenerate_audio=regenerate_audio,
            checkpoint=checkpoint,
            report=report,
            on_usage=record_live_usage,
        )
        image_kwargs = dict(
            script=script,
            img_gen_factory=img_gen_factory,
            image_model=image_model,
            image_size=image_size,
            image_context_window=image_context_window,
            images_dir=images_dir,
            thumbnails_dir=thumbnails_dir,
            dimensions=dimensions,
            enable_end_screen=enable_end_screen,
            end_screen_template=end_screen_template,
            enable_thumbnail=enable_thumbnail,
            thumbnail_template=thumbnail_template,
            regenerate_images=regenerate_images,
            image_call_delay_seconds=image_call_delay,
            checkpoint=checkpoint,
            report=report,
            on_usage=record_live_usage,
        )

        gen_phase_t0 = time.perf_counter()
        try:
            if parallel_enabled:
                report("generating_audio_and_images_in_parallel")
                with ThreadPoolExecutor(max_workers=2, thread_name_prefix="story_gen") as pool:
                    audio_future = pool.submit(self._run_audio_track, **audio_kwargs)
                    image_future = pool.submit(self._run_image_track, **image_kwargs)
                    # Wait for both tracks to finish or collect error cleanly so completed scenes still checkpoint
                    audio_err: Exception | None = None
                    image_err: Exception | None = None
                    try:
                        audio_out = audio_future.result()
                    except Exception as exc:
                        audio_err = exc
                    try:
                        image_out = image_future.result()
                    except Exception as exc:
                        image_err = exc
                    if audio_err is not None:
                        raise audio_err
                    if image_err is not None:
                        raise image_err
            else:
                audio_out = self._run_audio_track(**audio_kwargs)
                image_out = self._run_image_track(**image_kwargs)
        except Exception as exc:
            checkpoint.mark_failed(str(exc))
            flush_live_manifest(
                "llm_calls_failed",
                run_status="failed",
                llm_status="FAILED",
                write_static_dashboard=True,
            )
            raise
        gen_phase_sec = time.perf_counter() - gen_phase_t0
        flush_live_manifest("stitching_video", run_status="running", llm_status="ENDED")

        # 4. Resolve final video timeline segments
        report("resolving_timeline")
        segments, scene_results = self._plan_video_segments(
            script=script,
            scene_image_paths=image_out.scene_image_paths,
            scene_reference_map=image_out.scene_reference_map,
            scene_audio_paths=audio_out.scene_audio_paths,
            scene_audio_durations=audio_out.scene_audio_durations,
            ending_image_path=image_out.ending_image_path,
            ending_audio_duration=audio_out.ending_audio_duration,
            end_screen_path=image_out.end_screen_path,
            end_screen_duration_sec=end_screen_duration,
            total_audio_duration=audio_out.total_audio_duration,
            pause_sec=pause_sec,
            sync_mode=sync_mode,
        )

        total_video_duration = sum(seg.duration_sec for seg in segments)

        # Optional local SFX files matching scene numbers
        sfx_dir = Path(opts.sfx_dir) if opts.sfx_dir else None
        sfx_tracks: list[SFXTrack] = []
        for sr in scene_results:
            sfx_file = _find_optional_sfx_file(sfx_dir, sr.scene_number)
            if sfx_file:
                sfx_tracks.append(SFXTrack(audio_path=sfx_file, start_sec=sr.video_start_sec))

        # 5. Stitch 16:9 images + narration into final MP4 video
        report("stitching_video")
        stitch_t0 = time.perf_counter()
        video_path = output_dir / "story_video.mp4"
        stitch_video(
            segments=segments,
            narration_audio_path=narration_wav_path,
            output_video_path=video_path,
            dimensions=dimensions,
            fps=video_fps,
            crossfade_seconds=crossfade_sec,
            sfx_tracks=sfx_tracks,
        )
        stitch_sec = time.perf_counter() - stitch_t0
        total_wall_sec = time.perf_counter() - pipeline_t0

        sequential_est = audio_out.wall_sec + image_out.wall_sec
        saved_sec = max(0.0, sequential_est - gen_phase_sec) if parallel_enabled else 0.0

        timing_stats = TimingStats(
            parallel_enabled=parallel_enabled,
            audio_track_sec=round(audio_out.wall_sec, 3),
            image_track_sec=round(image_out.wall_sec, 3),
            video_stitch_sec=round(stitch_sec, 3),
            total_wall_sec=round(total_wall_sec, 3),
            estimated_time_saved_sec=round(saved_sec, 3),
        )
        usage_summary = build_usage_summary(
            entries=[*audio_out.usage_entries, *image_out.usage_entries],
            timing=timing_stats,
            usd_to_inr_rate=usd_to_inr_rate,
            fx_source=fx_source,
        )

        # 6. Write manifest & standalone interactive HTML dashboard
        report("writing_manifest_and_dashboard")
        manifest_path = output_dir / "manifest.json"
        dashboard_path = output_dir / "dashboard.html"
        result = PipelineResult(
            story_name=script.story_name,
            output_dir=str(output_dir.resolve()),
            images_dir=str(images_dir.resolve()),
            video_path=str(video_path.resolve()),
            narration_audio_path=str(narration_wav_path.resolve()),
            manifest_path=str(manifest_path.resolve()),
            dashboard_path=str(dashboard_path.resolve()),
            total_audio_duration_sec=round(audio_out.total_audio_duration, 3),
            total_video_duration_sec=round(total_video_duration, 3),
            video_resolution=f"{video_resolution} ({dimensions[0]}x{dimensions[1]})",
            sync_mode=sync_mode,
            tts_model=tts_model,
            tts_voice=tts_voice,
            image_model=image_model,
            scenes=scene_results,
            end_screen_path=str(image_out.end_screen_path.resolve()) if image_out.end_screen_path else None,
            thumbnail_path=str(image_out.thumbnail_path.resolve()) if image_out.thumbnail_path else None,
            ending_audio_path=(
                str(audio_out.ending_audio_path.resolve()) if audio_out.ending_audio_path else None
            ),
            ending_audio_duration_sec=(
                round(audio_out.ending_audio_duration, 3)
                if audio_out.ending_audio_duration is not None
                else None
            ),
            usage=usage_summary,
            created_at=ts,
        )

        result_dict = result.model_dump(mode="json")
        write_run_dashboard(output_dir, result_dict)

        manifest_payload = {
            "status": "completed",
            "llm_status": "ENDED",
            "llm_calls_ended": True,
            "current_stage": "completed",
            "usd_to_inr_rate": usd_to_inr_rate,
            "fx_source": fx_source,
            "checkpoint_path": str(checkpoint.checkpoint_path.resolve()),
            "result": result_dict,
            "system_instruction": system_instruction,
            "preamble": script.preamble,
            "thumbnail_spec": script.thumbnail.model_dump(mode="json") if script.thumbnail else None,
            "sfx_cues": [
                {
                    "scene_number": sr.scene_number,
                    "scene_title": sr.scene_title,
                    "start_sec": sr.video_start_sec,
                    "end_sec": sr.video_end_sec,
                    "sfx": sr.sfx,
                }
                for sr in scene_results
                if sr.sfx
            ]
            + (
                [
                    {
                        "scene_number": None,
                        "scene_title": "Ending",
                        "start_sec": scene_results[-1].video_end_sec if scene_results else 0.0,
                        "end_sec": round(total_video_duration, 3),
                        "sfx": script.ending.sfx,
                    }
                ]
                if script.ending and script.ending.sfx
                else []
            ),
        }
        manifest_path.write_text(
            json.dumps(manifest_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        checkpoint.mark_completed(video_path)

        report("completed")
        return result

    def _plan_video_segments(
        self,
        *,
        script: StoryScript,
        scene_image_paths: dict[int, Path],
        scene_reference_map: dict[int, list[int]],
        scene_audio_paths: dict[int, Path | None],
        scene_audio_durations: dict[int, float | None],
        ending_image_path: Path | None,
        ending_audio_duration: float | None,
        end_screen_path: Path | None,
        end_screen_duration_sec: float,
        total_audio_duration: float,
        pause_sec: float,
        sync_mode: str,
    ) -> tuple[list[VideoSegment], list[SceneAssetResult]]:
        """Compute exact video display windows for every scene image."""
        segments: list[VideoSegment] = []
        results: list[SceneAssetResult] = []

        tail_pad = 1.2

        if sync_mode == "audio_sync":
            cursor = 0.0
            for idx, scene in enumerate(script.scenes):
                is_last_scene = idx == len(script.scenes) - 1
                spoken = scene_audio_durations.get(scene.number)
                if spoken is None or spoken <= 0:
                    spoken = scene.scripted_duration_sec or 5.0

                has_following_audio = (not is_last_scene) or bool(ending_audio_duration)
                seg_dur = spoken + (pause_sec if has_following_audio else 0.0)

                start = cursor
                end = cursor + seg_dur
                cursor = end

                segments.append(
                    VideoSegment(
                        image_path=scene_image_paths[scene.number],
                        duration_sec=seg_dur,
                        label=f"scene_{scene.number:02d}",
                    )
                )
                results.append(
                    SceneAssetResult(
                        scene_number=scene.number,
                        scene_title=scene.title,
                        image_path=str(scene_image_paths[scene.number].resolve()),
                        audio_path=(
                            str(scene_audio_paths[scene.number].resolve())
                            if scene_audio_paths.get(scene.number)
                            else None
                        ),
                        audio_duration_sec=(
                            round(spoken, 3) if scene_audio_durations.get(scene.number) is not None else None
                        ),
                        video_start_sec=round(start, 3),
                        video_end_sec=round(end, 3),
                        video_duration_sec=round(seg_dur, 3),
                        visual_prompt=scene.visual_prompt,
                        sfx=scene.sfx,
                        reference_scene_numbers=scene_reference_map.get(scene.number, []),
                    )
                )

            remaining = max(0.0, total_audio_duration - cursor)
            if ending_image_path is not None and (ending_audio_duration or remaining > 0):
                end_dur = max(ending_audio_duration or 0.0, remaining) + (0.5 if end_screen_path else tail_pad)
                segments.append(
                    VideoSegment(
                        image_path=ending_image_path,
                        duration_sec=end_dur,
                        label="ending",
                    )
                )
                if end_screen_path is not None:
                    segments.append(
                        VideoSegment(
                            image_path=end_screen_path,
                            duration_sec=end_screen_duration_sec,
                            label="end_screen",
                        )
                    )
            elif end_screen_path is not None:
                end_screen_dur = max(end_screen_duration_sec, remaining + tail_pad)
                segments.append(
                    VideoSegment(
                        image_path=end_screen_path,
                        duration_sec=end_screen_dur,
                        label="end_screen",
                    )
                )
            elif segments:
                extra = remaining + tail_pad
                last_seg = segments[-1]
                segments[-1] = VideoSegment(
                    image_path=last_seg.image_path,
                    duration_sec=last_seg.duration_sec + extra,
                    label=last_seg.label,
                )
                results[-1].video_end_sec = round(results[-1].video_end_sec + extra, 3)
                results[-1].video_duration_sec = round(results[-1].video_duration_sec + extra, 3)

            return segments, results

        # Default: "timeline" mode — honor scripted scene timestamps
        cursor = 0.0
        for idx, scene in enumerate(script.scenes):
            next_scene = script.scenes[idx + 1] if idx + 1 < len(script.scenes) else None

            if scene.start_sec is not None and scene.end_sec is not None:
                start = cursor
                target_end = scene.end_sec
                if next_scene and next_scene.start_sec is not None and next_scene.start_sec > target_end:
                    target_end = next_scene.start_sec
                seg_dur = max(0.5, target_end - start)
            else:
                start = cursor
                spoken = scene_audio_durations.get(scene.number) or 5.0
                seg_dur = max(0.5, spoken + pause_sec)

            end = start + seg_dur
            cursor = end

            segments.append(
                VideoSegment(
                    image_path=scene_image_paths[scene.number],
                    duration_sec=seg_dur,
                    label=f"scene_{scene.number:02d}",
                )
            )
            results.append(
                SceneAssetResult(
                    scene_number=scene.number,
                    scene_title=scene.title,
                    image_path=str(scene_image_paths[scene.number].resolve()),
                    audio_path=(
                        str(scene_audio_paths[scene.number].resolve())
                        if scene_audio_paths.get(scene.number)
                        else None
                    ),
                    audio_duration_sec=(
                        round(scene_audio_durations[scene.number], 3)
                        if scene_audio_durations.get(scene.number) is not None
                        else None
                    ),
                    video_start_sec=round(start, 3),
                    video_end_sec=round(end, 3),
                    video_duration_sec=round(seg_dur, 3),
                    visual_prompt=scene.visual_prompt,
                    sfx=scene.sfx,
                    reference_scene_numbers=scene_reference_map.get(scene.number, []),
                )
            )

        remaining = max(0.0, total_audio_duration - cursor)
        if ending_image_path is not None:
            end_dur = max(
                ending_audio_duration or 0.0,
                remaining,
                3.0,
            ) + (0.5 if end_screen_path else tail_pad)
            segments.append(
                VideoSegment(
                    image_path=ending_image_path,
                    duration_sec=end_dur,
                    label="ending",
                )
            )
            if end_screen_path is not None:
                segments.append(
                    VideoSegment(
                        image_path=end_screen_path,
                        duration_sec=end_screen_duration_sec,
                        label="end_screen",
                    )
                )
        elif end_screen_path is not None:
            end_screen_dur = max(end_screen_duration_sec, remaining + tail_pad)
            segments.append(
                VideoSegment(
                    image_path=end_screen_path,
                    duration_sec=end_screen_dur,
                    label="end_screen",
                )
            )
        elif total_audio_duration > cursor and segments:
            extra = (total_audio_duration - cursor) + tail_pad
            last_seg = segments[-1]
            segments[-1] = VideoSegment(
                image_path=last_seg.image_path,
                duration_sec=last_seg.duration_sec + extra,
                label=last_seg.label,
            )
            results[-1].video_end_sec = round(results[-1].video_end_sec + extra, 3)
            results[-1].video_duration_sec = round(results[-1].video_duration_sec + extra, 3)

        return segments, results
