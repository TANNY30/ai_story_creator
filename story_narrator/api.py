"""FastAPI HTTP service for Hindi horror story narration and video generation."""

from __future__ import annotations

import logging
import threading
import unicodedata
import uuid
from datetime import datetime
from pathlib import Path
from typing import Literal

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from story_narrator import __version__
from story_narrator.config import Settings, get_settings
from story_narrator.dashboard import load_run_manifests, render_dashboard_html
from story_narrator.models import GenerationOptions, JobStatus, PipelineResult, StoryScript
from story_narrator.parser import StoryParseError, parse_story_script
from story_narrator.pipeline import StoryNarratorPipeline
from story_narrator.usage import fetch_usd_to_inr_rate
from story_narrator.video import resolve_ffmpeg_executable

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parent.parent


class ParseStoryRequest(BaseModel):
    story_text: str | None = Field(
        default=None,
        description="Raw Hindi story script text. If omitted, reads root input_story.txt.",
    )


class GenerateStoryRequest(BaseModel):
    story_text: str | None = Field(
        default=None,
        description="Raw Hindi story script text. If omitted, reads root input_story.txt.",
    )
    options: GenerationOptions | None = Field(
        default=None,
        description="Optional overrides for TTS, image generation, resolution, or sync mode.",
    )
    async_mode: bool = Field(
        default=False,
        description="If true, queue generation in the background and return a job_id.",
    )


def _resolve_story_text(story_text: str | None, cfg: Settings) -> str:
    """Return provided story_text or read from the root input_story.txt file."""
    if story_text is not None and story_text.strip():
        return story_text

    input_path = cfg.input_story_file
    if not input_path.is_file():
        root_candidate = PROJECT_ROOT / input_path
        if root_candidate.is_file():
            input_path = root_candidate
        else:
            raise HTTPException(
                status_code=404,
                detail=f"No story_text provided and default input file not found: {cfg.input_story_file}",
            )

    return input_path.read_text(encoding="utf-8")


def create_app(
    pipeline: StoryNarratorPipeline | None = None,
    settings: Settings | None = None,
) -> FastAPI:
    """Create and configure the StoryNarrator FastAPI application."""
    cfg = settings or (pipeline.settings if pipeline else get_settings())
    runner = pipeline or StoryNarratorPipeline(settings=cfg)

    app = FastAPI(
        title="StoryNarrator Service",
        version=__version__,
        description=(
            "Narrates Hindi horror story scripts using Gemini 3.1 Flash TTS (Algenib voice), "
            "generates 16:9 1080p/2K scene visuals, and stitches them into MP4 videos."
        ),
    )

    jobs: dict[str, JobStatus] = {}
    jobs_lock = threading.Lock()

    def _run_job(job_id: str, story_text: str, options: GenerationOptions | None) -> None:
        def on_stage(stage: str) -> None:
            with jobs_lock:
                if job_id in jobs:
                    jobs[job_id].stage = stage
                    jobs[job_id].updated_at = datetime.now()

        with jobs_lock:
            jobs[job_id].status = "running"
            jobs[job_id].stage = "starting"
            jobs[job_id].updated_at = datetime.now()

        try:
            result = runner.run(story_text, options=options, progress_callback=on_stage)
            with jobs_lock:
                jobs[job_id].status = "completed"
                jobs[job_id].story_name = result.story_name
                jobs[job_id].stage = "completed"
                jobs[job_id].result = result
                jobs[job_id].updated_at = datetime.now()
        except Exception as exc:
            logger.exception("Background generation job %s failed", job_id)
            with jobs_lock:
                jobs[job_id].status = "failed"
                jobs[job_id].stage = "failed"
                jobs[job_id].error = str(exc)
                jobs[job_id].updated_at = datetime.now()

    @app.get("/health")
    def health() -> dict:
        ffmpeg_ok = True
        ffmpeg_path = None
        try:
            ffmpeg_path = resolve_ffmpeg_executable()
        except Exception:
            ffmpeg_ok = False

        return {
            "status": "ok",
            "version": __version__,
            "tts_model": cfg.tts_model,
            "tts_voice": cfg.tts_voice,
            "image_model": cfg.image_model,
            "image_size": cfg.image_size,
            "video_resolution": cfg.video_resolution,
            "sync_mode": cfg.sync_mode,
            "input_story_file": str(cfg.input_story_file),
            "images_output_dir": str(cfg.images_output_dir),
            "thumbnails_output_dir": str(cfg.thumbnails_output_dir),
            "auth_mode": cfg.auth_mode,
            "gcp_project": cfg.gcp_project,
            "gcp_location": cfg.gcp_location,
            "gcp_service_account": cfg.gcp_service_account,
            "google_application_credentials_configured": bool(cfg.google_application_credentials),
            "gemini_api_key_configured": bool(cfg.gemini_api_key),
            "ffmpeg_available": ffmpeg_ok,
            "ffmpeg_path": ffmpeg_path,
        }

    @app.post("/parse", response_model=StoryScript)
    def parse_script_endpoint(req: ParseStoryRequest | None = None) -> StoryScript:
        """Parse a story script (or root input_story.txt when story_text is omitted)."""
        story_text = _resolve_story_text(req.story_text if req else None, cfg)
        try:
            return parse_story_script(story_text)
        except StoryParseError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/generate", response_model=PipelineResult | JobStatus)
    def generate_story(
        background_tasks: BackgroundTasks,
        req: GenerateStoryRequest | None = None,
    ):
        """Generate narration audio, 16:9 images, and stitched MP4 video.

        If story_text is omitted, reads the root input_story.txt file automatically.
        """
        request_obj = req or GenerateStoryRequest()
        story_text = _resolve_story_text(request_obj.story_text, cfg)

        # Validate script synchronously up front so bad scripts fail fast with 400
        try:
            parsed = parse_story_script(story_text)
        except StoryParseError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if request_obj.async_mode:
            now = datetime.now()
            job_id = str(uuid.uuid4())
            job = JobStatus(
                job_id=job_id,
                status="queued",
                story_name=parsed.story_name,
                stage="queued",
                created_at=now,
                updated_at=now,
            )
            with jobs_lock:
                jobs[job_id] = job
            background_tasks.add_task(_run_job, job_id, story_text, request_obj.options)
            return JSONResponse(status_code=202, content=job.model_dump(mode="json"))

        try:
            return runner.run(story_text, options=request_obj.options)
        except StoryParseError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Story generation failed")
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/generate/file", response_model=PipelineResult | JobStatus)
    async def generate_story_from_file(
        background_tasks: BackgroundTasks,
        file: UploadFile = File(..., description="UTF-8 Hindi story script (.txt)."),
        video_resolution: Literal["1080p", "2k"] | None = Query(default=None),
        sync_mode: Literal["timeline", "audio_sync"] | None = Query(default=None),
        async_mode: bool = Query(default=False),
    ):
        """Upload a .txt story script and generate the narrated 16:9 horror video."""
        raw_bytes = await file.read()
        try:
            story_text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise HTTPException(status_code=400, detail="Uploaded file must be UTF-8 encoded text.") from exc

        options = GenerationOptions(
            video_resolution=video_resolution,
            sync_mode=sync_mode,
        )
        req = GenerateStoryRequest(
            story_text=story_text,
            options=options,
            async_mode=async_mode,
        )
        return generate_story(background_tasks, req)

    @app.get("/jobs", response_model=list[JobStatus])
    def list_jobs() -> list[JobStatus]:
        with jobs_lock:
            return list(jobs.values())

    @app.get("/jobs/{job_id}", response_model=JobStatus)
    def get_job(job_id: str) -> JobStatus:
        with jobs_lock:
            job = jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
        return job

    @app.get("/api/fx")
    def get_fx_rate() -> dict:
        """Return current USD -> INR exchange rate used for dashboard pricing."""
        rate, source = fetch_usd_to_inr_rate()
        return {"usd_to_inr": rate, "source": source}

    @app.get("/api/runs")
    def list_runs() -> list[dict]:
        """Return all generated story run manifests (including token usage & context telemetry)."""
        return load_run_manifests(cfg.output_base_dir)

    @app.get("/api/runs/{run_id}")
    def get_run(run_id: str) -> dict:
        """Return manifest and token telemetry for a specific run directory."""
        norm_id = unicodedata.normalize("NFC", run_id)
        for run in load_run_manifests(cfg.output_base_dir):
            if run["run_id"] == norm_id:
                return run
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")

    @app.get("/dashboard", response_class=HTMLResponse)
    def dashboard_page(
        run_id: str | None = Query(default=None),
        story_name: str | None = Query(default=None),
    ) -> HTMLResponse:
        """Interactive token usage and scene-by-scene context window dashboard."""
        runs = load_run_manifests(cfg.output_base_dir)
        html = render_dashboard_html(
            runs,
            initial_run_id=run_id,
            expected_story_name=story_name,
            live_api_mode=True,
        )
        return HTMLResponse(content=html)

    return app


app = create_app()
