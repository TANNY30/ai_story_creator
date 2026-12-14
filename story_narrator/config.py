"""Configuration management for StoryNarrator."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_SYSTEM_INSTRUCTION = (
    "Narrate this Hindi horror story in a slow, eerie, suspenseful midnight-radio tone. "
    "Keep your voice low and hushed whereever required, pause dramatically after ellipses but don't pause for more than 2 seconds, and let fear creep "
    "into your breath during tense moments. Start narration by mentioning story name in the start itself."
)

RESOLUTION_MAP: dict[str, tuple[int, int]] = {
    "1080p": (1920, 1080),
    "2k": (2560, 1440),
}


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    auth_mode: Literal["vertex_ai", "api_key"] = Field(
        default="vertex_ai",
        description="Authentication backend: 'vertex_ai' (GCP service account) or 'api_key' (Gemini Developer API).",
    )
    gcp_project: str = Field(
        default="example-tanmay-dev",
        description="GCP Project ID for Vertex AI (GCP_PROJECT).",
    )
    gcp_location: str = Field(
        default="global",
        description="Vertex AI location (GCP_LOCATION). Gemini 3.1 preview models use 'global'.",
    )
    gcp_service_account: str = Field(
        default="content-creation-522@example-tanmay-dev.iam.gserviceaccount.com",
        description="GCP service account email used to authenticate Vertex AI requests.",
    )
    google_application_credentials: str = Field(
        default="",
        description=(
            "Optional path to a downloaded GCP service account JSON key file "
            "(GOOGLE_APPLICATION_CREDENTIALS). Leave blank to use keyless ADC impersonation."
        ),
    )
    gemini_api_key: str = Field(
        default="",
        description="Optional Google Gemini Developer API key (only used when AUTH_MODE=api_key).",
    )
    tts_model: str = Field(
        default="",
        description="TTS model identifier — must be set via TTS_MODEL in .env.",
    )
    tts_voice: str = Field(
        default="Algenib",
        description="Prebuilt Gemini TTS voice name (TTS_VOICE in .env).",
    )
    system_instruction: str = Field(
        default=DEFAULT_SYSTEM_INSTRUCTION,
        description="Narration style / director instructions for Gemini TTS.",
    )
    image_model: str = Field(
        default="",
        description="Image generation model identifier — must be set via IMAGE_MODEL in .env.",
    )
    image_size: Literal["1K", "2K", "4K"] = Field(
        default="2K",
        description="Requested image generation resolution tier for Gemini image models.",
    )
    image_context_window: int = Field(
        default=3,
        ge=0,
        le=10,
        description=(
            "Maximum number of previously generated scene images passed as visual continuity "
            "references when generating the next scene (0 disables cross-scene image context)."
        ),
    )
    video_resolution: Literal["1080p", "2k"] = Field(
        default="1080p",
        description="Output 16:9 video resolution: 1080p (1920x1080) or 2k (2560x1440).",
    )
    video_fps: int = Field(
        default=24,
        ge=1,
        le=60,
        description="Output video frame rate.",
    )
    video_crossfade_seconds: float = Field(
        default=0.5,
        ge=0.0,
        le=3.0,
        description="Crossfade duration between consecutive scene images (0 disables crossfade).",
    )
    inter_scene_pause_seconds: float = Field(
        default=1.0,
        ge=0.0,
        le=5.0,
        description="Suspenseful silence inserted between scene narration segments.",
    )
    sync_mode: Literal["timeline", "audio_sync"] = Field(
        default="audio_sync",
        description=(
            "'audio_sync' (default) aligns each scene image to its exact generated scene audio duration "
            "and displays the end screen during Ending narration; 'timeline' follows scripted timestamps."
        ),
    )
    output_base_dir: Path = Field(
        default=Path("output"),
        description="Base directory where output/[storyname_date] subdirectories are created.",
    )
    images_output_dir: Path = Field(
        default=Path("images_generated"),
        description="Root subdirectory where generated scene images are saved (images_generated/[storyname_date]).",
    )
    enable_end_screen: bool = Field(
        default=True,
        description="Whether to generate and append the branded horror end screen at the end of the video.",
    )
    end_screen_duration_seconds: float = Field(
        default=8.0,
        ge=1.0,
        le=30.0,
        description="Minimum duration in seconds to display the end screen frame at the end of the video.",
    )
    end_screen_template_path: Path = Field(
        default=Path("assets/end_screen_reference.jpg"),
        description="Path to the reference end-screen layout image.",
    )
    thumbnails_output_dir: Path = Field(
        default=Path("thumbnails"),
        description="Root subdirectory where generated YouTube thumbnails are saved (thumbnails/[storyname_date]).",
    )
    logging_dir: Path = Field(
        default=Path("logging"),
        description="Root subdirectory where per-story resume checkpoints and run logs are saved.",
    )
    enable_thumbnail: bool = Field(
        default=True,
        description="Whether to generate a 16:9 YouTube thumbnail based on the thumbnail template and script instructions.",
    )
    thumbnail_template_path: Path = Field(
        default=Path("assets/thumbnail_reference.jpg"),
        description="Path to the reference YouTube thumbnail layout image.",
    )
    input_story_file: Path = Field(
        default=Path("input_story.txt"),
        description="Default root input story text file read when the application runs.",
    )
    max_retries: int = Field(
        default=5,
        ge=1,
        le=10,
        description="Retry attempts for transient Gemini API failures (including 429 rate limits).",
    )
    retry_backoff_seconds: float = Field(
        default=2.0,
        ge=0.1,
        le=60.0,
        description="Base backoff duration in seconds between non-429 retries.",
    )
    rate_limit_backoff_seconds: float = Field(
        default=15.0,
        ge=1.0,
        le=120.0,
        description="Base backoff duration in seconds on 429 RESOURCE_EXHAUSTED rate-limit errors.",
    )
    image_call_delay_seconds: float = Field(
        default=4.0,
        ge=0.0,
        le=60.0,
        description="Gentle pacing delay in seconds between consecutive image API calls to avoid 429 RPM spikes.",
    )
    parallel_generation: bool = Field(
        default=True,
        description="Run audio (TTS) generation and image generation concurrently in parallel threads.",
    )
    regenerate_images: bool = Field(
        default=False,
        description="If false, reuse existing scene/end-screen/thumbnail PNGs found in the current story's folder.",
    )
    regenerate_audio: bool = Field(
        default=False,
        description="If false, reuse existing scene/ending WAV files found in the current story's output/audio/ folder.",
    )

    def get_video_dimensions(self, resolution: str | None = None) -> tuple[int, int]:
        """Return (width, height) for the chosen 16:9 resolution."""
        key = (resolution or self.video_resolution).lower()
        if key not in RESOLUTION_MAP:
            raise ValueError(f"Unsupported resolution '{key}'. Choose from: {list(RESOLUTION_MAP)}")
        return RESOLUTION_MAP[key]


def get_settings() -> Settings:
    """Return a freshly loaded Settings instance."""
    return Settings()
