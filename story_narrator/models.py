"""Data models for parsed scripts, generation options, and pipeline outputs."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class Scene(BaseModel):
    """A single parsed scene from the Hindi story script."""

    number: int = Field(..., ge=1, description="1-based scene number.")
    title: str = Field(default="", description="Optional scene title from the header.")
    raw_timeline: str = Field(default="", description="Original timestamp line from script.")
    raw_start_sec: float | None = Field(default=None, description="Parsed raw start timestamp in seconds.")
    raw_end_sec: float | None = Field(default=None, description="Parsed raw end timestamp in seconds.")
    start_sec: float | None = Field(default=None, description="Resolved absolute start time in seconds.")
    end_sec: float | None = Field(default=None, description="Resolved absolute end time in seconds.")
    narration: str = Field(default="", description="Clean Devanagari/Hindi narration text only.")
    visual_prompt: str = Field(default="", description="Image generation instruction for this scene.")
    sfx: str = Field(default="", description="SFX editing cue (excluded from voiceover).")

    @property
    def scripted_duration_sec(self) -> float | None:
        if self.start_sec is not None and self.end_sec is not None and self.end_sec > self.start_sec:
            return self.end_sec - self.start_sec
        return None


class EndingSection(BaseModel):
    """Optional trailing ending narration section."""

    narration: str = Field(default="", description="Ending voiceover text.")
    visual_prompt: str = Field(default="", description="Optional visual prompt for ending.")
    sfx: str = Field(default="", description="Optional SFX cue for ending.")


class ThumbnailSpec(BaseModel):
    """Parsed instructions from the 'Scene images and thumbnail' section."""

    raw_instructions: str = Field(
        default="",
        description="Complete text of the Scene images and thumbnail section.",
    )
    scene_guidance: str = Field(
        default="",
        description="Optional story-wide visual consistency guidance for scene images.",
    )
    thumbnail_text_items: list[str] = Field(
        default_factory=list,
        description="Bullet lines specifying exact text overlays for the thumbnail.",
    )
    thumbnail_visual: str = Field(
        default="",
        description="Specific visual description for the thumbnail foreground/background.",
    )


class StoryScript(BaseModel):
    """Complete parsed Hindi story script."""

    story_name: str = Field(..., min_length=1, description="Story title.")
    preamble: str = Field(default="", description="Non-spoken editing instructions before Scene 1.")
    scenes: list[Scene] = Field(default_factory=list, description="Ordered list of scenes.")
    ending: EndingSection | None = Field(default=None, description="Optional ending narration section.")
    thumbnail: ThumbnailSpec | None = Field(
        default=None,
        description="Optional scene-wide guidance and YouTube thumbnail specification.",
    )

    @property
    def total_scripted_duration_sec(self) -> float:
        ends = [s.end_sec for s in self.scenes if s.end_sec is not None]
        return max(ends) if ends else 0.0


class GenerationOptions(BaseModel):
    """Per-request overrides for story narration and video generation."""

    tts_model: str | None = None
    tts_voice: str | None = None
    system_instruction: str | None = None
    image_model: str | None = None
    image_size: Literal["1K", "2K", "4K"] | None = None
    image_context_window: int | None = Field(
        default=None,
        ge=0,
        le=10,
        description="Number of previous scene images to pass as visual continuity context.",
    )
    video_resolution: Literal["1080p", "2k"] | None = None
    video_fps: int | None = Field(default=None, ge=1, le=60)
    video_crossfade_seconds: float | None = Field(default=None, ge=0.0, le=3.0)
    inter_scene_pause_seconds: float | None = Field(default=None, ge=0.0, le=5.0)
    sync_mode: Literal["timeline", "audio_sync"] | None = None
    output_base_dir: str | None = None
    images_output_dir: str | None = None
    thumbnails_output_dir: str | None = None
    enable_end_screen: bool | None = None
    end_screen_duration_seconds: float | None = Field(default=None, ge=1.0, le=30.0)
    end_screen_template_path: str | None = None
    enable_thumbnail: bool | None = None
    thumbnail_template_path: str | None = None
    sfx_dir: str | None = Field(
        default=None,
        description="Optional directory containing scene_01.wav/mp3 etc. to mix under narration.",
    )
    single_pass_tts: bool = Field(
        default=False,
        description="If true, send full narration in one TTS request instead of per-scene generation.",
    )
    parallel_generation: bool | None = Field(
        default=None,
        description="Override whether audio and image generation execute in parallel.",
    )
    regenerate_images: bool | None = Field(
        default=None,
        description="If true, regenerate images even if files already exist in this story's folder.",
    )
    regenerate_audio: bool | None = Field(
        default=None,
        description="If true, regenerate audio WAVs even if files already exist in this story's audio folder.",
    )
    reset_checkpoint: bool = Field(
        default=False,
        description="If true, ignore/reset any existing checkpoint under logging/ and regenerate from scratch.",
    )


class TokenUsageEntry(BaseModel):
    """Per-call token usage and context window metrics for audio or image generation."""

    stage_id: str = Field(..., description="Stable stage key, e.g. scene_01, ending_narration, end_screen, thumbnail.")
    stage_label: str = Field(..., description="Human-readable X-axis label, e.g. 'Scene 1', 'Ending Narration', 'Thumbnail'.")
    stage_order: int = Field(..., description="Chronological sort key for charting.")
    modality: Literal["audio", "image"] = Field(..., description="Whether this call generated audio or an image.")
    model: str = Field(..., description="Model identifier used for this call.")
    input_tokens: int = Field(default=0, ge=0, description="Prompt / input token count.")
    output_tokens: int = Field(default=0, ge=0, description="Generated audio or image output token count.")
    thoughts_tokens: int = Field(default=0, ge=0, description="Optional model reasoning/thoughts tokens.")
    total_tokens: int = Field(default=0, ge=0, description="Total token count for this call.")
    context_window_tokens: int = Field(
        default=0,
        ge=0,
        description="Current context window occupancy (prompt/input tokens sent for this step).",
    )
    context_window_limit: int = Field(
        default=0,
        ge=0,
        description="Model input context window ceiling in tokens.",
    )
    reference_images_count: int = Field(
        default=0,
        ge=0,
        description="Number of reference images included in context (for image calls).",
    )
    reference_scene_numbers: list[int] = Field(default_factory=list)
    latency_sec: float = Field(default=0.0, ge=0.0, description="Wall-clock duration of this API call.")
    estimated_cost_usd: float = Field(default=0.0, ge=0.0, description="Estimated USD cost for this call.")
    usage_source: Literal["api", "estimated", "cached"] = Field(
        default="api",
        description="'api' from Gemini response.usage_metadata, 'estimated', or 'cached' when reused from a prior run.",
    )
    is_cached: bool = Field(
        default=False,
        description="True if this stage was reused from a prior run; token counts reflect tokens used in that prior run.",
    )
    prior_run_usage_source: Literal["api", "estimated"] | None = Field(
        default=None,
        description="Whether the preserved prior-run token counts came from 'api' metadata or 'estimated'.",
    )


class TimingStats(BaseModel):
    """Wall-clock timing breakdown showing parallel vs sequential speedup."""

    parallel_enabled: bool = True
    audio_track_sec: float = 0.0
    image_track_sec: float = 0.0
    video_stitch_sec: float = 0.0
    total_wall_sec: float = 0.0
    estimated_time_saved_sec: float = 0.0


class UsageSummary(BaseModel):
    """Aggregated full-story token usage, INR/USD cost estimates, and per-stage entries."""

    audio_input_tokens: int = 0
    audio_output_tokens: int = 0
    audio_total_tokens: int = 0
    audio_estimated_cost_usd: float = 0.0
    image_input_tokens: int = 0
    image_output_tokens: int = 0
    image_total_tokens: int = 0
    image_estimated_cost_usd: float = 0.0
    grand_total_tokens: int = 0
    grand_estimated_cost_usd: float = 0.0
    new_tokens_this_run: int = 0
    cached_tokens_previous_run: int = 0
    this_run_estimated_cost_usd: float = 0.0
    previous_run_estimated_cost_usd: float = 0.0
    usd_to_inr_rate: float = 86.5
    fx_source: str = "fallback"
    timing: TimingStats = Field(default_factory=TimingStats)
    entries: list[TokenUsageEntry] = Field(default_factory=list)


class SceneAssetResult(BaseModel):
    """Generated assets and resolved timing for one scene."""

    scene_number: int
    scene_title: str
    image_path: str
    audio_path: str | None = None
    audio_duration_sec: float | None = None
    video_start_sec: float
    video_end_sec: float
    video_duration_sec: float
    visual_prompt: str
    sfx: str
    reference_scene_numbers: list[int] = Field(
        default_factory=list,
        description="Previous scene numbers whose generated images were provided as visual context.",
    )


class PipelineResult(BaseModel):
    """Full result returned after story narration and video stitching completes."""

    story_name: str
    output_dir: str
    images_dir: str
    video_path: str
    narration_audio_path: str
    manifest_path: str
    dashboard_path: str | None = None
    total_audio_duration_sec: float
    total_video_duration_sec: float
    video_resolution: str
    sync_mode: str
    tts_model: str
    tts_voice: str
    image_model: str
    scenes: list[SceneAssetResult]
    end_screen_path: str | None = None
    thumbnail_path: str | None = None
    ending_audio_path: str | None = None
    ending_audio_duration_sec: float | None = None
    usage: UsageSummary | None = None
    created_at: datetime


class JobStatus(BaseModel):
    """Status record for asynchronous FastAPI generation jobs."""

    job_id: str
    status: Literal["queued", "running", "completed", "failed"]
    story_name: str | None = None
    stage: str = "queued"
    created_at: datetime
    updated_at: datetime
    result: PipelineResult | None = None
    error: str | None = None
