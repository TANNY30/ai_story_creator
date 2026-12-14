"""Tests for parallel audio/image generation, Gemini usage_metadata capture, and token dashboard."""

from __future__ import annotations

import io
import math
import struct
import threading
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient
from PIL import Image

from story_narrator.api import create_app
from story_narrator.config import DEFAULT_SYSTEM_INSTRUCTION, Settings
from story_narrator.images import GeminiImageGenerator
from story_narrator.pipeline import StoryNarratorPipeline
from story_narrator.tts import GeminiTTSNarrator, save_audio_bytes_as_wav
from story_narrator.usage import RawCallUsage


class SlowParallelTTSBackend:
    """Fake TTS backend that records thread ID and simulates latency + API usage."""

    def __init__(self, delay_sec: float = 0.12) -> None:
        self.delay_sec = delay_sec
        self.thread_ids: list[int] = []
        self.last_usage: RawCallUsage | None = None

    def synthesize_to_wav(
        self,
        text: str,
        output_path: Path,
        *,
        story_name: str | None = None,
        include_story_name: bool = False,
    ) -> float:
        self.thread_ids.append(threading.get_ident())
        time.sleep(self.delay_sec)
        rate = 24000
        n_samples = rate  # 1.0s
        pcm = struct.pack(f"<{n_samples}h", *[int(4000 * math.sin(2 * math.pi * 200 * i / rate)) for i in range(n_samples)])
        dur = save_audio_bytes_as_wav(pcm, output_path, mime_type=f"audio/L16;codec=pcm;rate={rate}")
        self.last_usage = RawCallUsage(
            input_tokens=320,
            output_tokens=650,
            total_tokens=970,
            peak_context_tokens=320,
            usage_source="api",
        )
        return dur


class SlowParallelImageBackend:
    """Fake Image backend that records thread ID, simulates latency, and grows context with refs."""

    def __init__(self, delay_sec: float = 0.12) -> None:
        self.delay_sec = delay_sec
        self.thread_ids: list[int] = []
        self.last_usage: RawCallUsage | None = None

    def _write_png(self, output_path: Path, dims: tuple[int, int]) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", dims, color=(20, 14, 30)).save(output_path, format="PNG")
        return output_path

    def generate_scene_image(
        self,
        visual_prompt: str,
        output_path: Path,
        *,
        story_name: str,
        scene_number: int,
        scene_title: str = "",
        target_dimensions: tuple[int, int] = (1920, 1080),
        previous_images=None,
        story_visual_guidance: str = "",
    ) -> Path:
        self.thread_ids.append(threading.get_ident())
        time.sleep(self.delay_sec)
        refs = len(previous_images or [])
        in_tok = 250 + refs * 400
        self.last_usage = RawCallUsage(
            input_tokens=in_tok,
            output_tokens=1680,
            total_tokens=in_tok + 1680,
            peak_context_tokens=in_tok,
            usage_source="api",
        )
        return self._write_png(output_path, target_dimensions)

    def generate_end_screen(
        self,
        story_name: str,
        output_path: Path,
        *,
        reference_template_path: Path | None = None,
        story_scene_images=None,
        target_dimensions: tuple[int, int] = (1920, 1080),
    ) -> Path:
        self.thread_ids.append(threading.get_ident())
        time.sleep(self.delay_sec)
        self.last_usage = RawCallUsage(
            input_tokens=1450,
            output_tokens=1680,
            total_tokens=3130,
            peak_context_tokens=1450,
            usage_source="api",
        )
        return self._write_png(output_path, target_dimensions)

    def generate_thumbnail(
        self,
        story_name: str,
        output_path: Path,
        *,
        thumbnail_spec=None,
        reference_template_path: Path | None = None,
        story_scene_images=None,
        target_dimensions: tuple[int, int] = (1920, 1080),
    ) -> Path:
        self.thread_ids.append(threading.get_ident())
        time.sleep(self.delay_sec)
        self.last_usage = RawCallUsage(
            input_tokens=1620,
            output_tokens=1680,
            total_tokens=3300,
            peak_context_tokens=1620,
            usage_source="api",
        )
        return self._write_png(output_path, target_dimensions)


STORY_FOR_DASHBOARD = """आख़िरी कमरा

Scene 1 — अंधेरा गलियारा
00:00–00:02 | Opening hookNarration:
गलियारे की बत्ती बुझ गई... और पैरों की आहट सुनाई दी।

Visual — Image 1: Dark foggy corridor with flickering red bulb.
SFX: Slow footsteps.

Scene 2 — बंद खिड़की
00:02–00:04 | EscalationNarration:
खिड़की पर किसी ने दस्तक दी... बाहर कोई खड़ा था।

Visual — Image 2: Cracked window with shadowy silhouette outside in moonlight.
SFX: Knocking on glass.

4. Ending narration — Subscribe CTA
ऐसी ही डरावनी कहानियों के लिए चैनल को सब्सक्राइब करें।

Scene images and thumbnail — 16:9
Thumbnail text:
- Top-left banner: हॉरर सीरीज़
- Main title in distressed white: आख़िरी कमरा
- Bottom banner: पूरी कहानी
"""


def test_real_usage_metadata_captured_in_tts_and_image_generators(tmp_path: Path, monkeypatch):
    pcm = struct.pack("<2400h", *([0] * 2400))
    buf = io.BytesIO()
    Image.new("RGB", (320, 180), color=(0, 0, 0)).save(buf, format="PNG")
    png_bytes = buf.getvalue()

    class FakeTTSModels:
        def generate_content(self, *, model, contents, config):
            part = SimpleNamespace(inline_data=SimpleNamespace(data=pcm, mime_type="audio/L16;codec=pcm;rate=24000"))
            meta = SimpleNamespace(
                prompt_token_count=412,
                candidates_token_count=1875,
                thoughts_token_count=0,
                total_token_count=2287,
            )
            return SimpleNamespace(
                candidates=[SimpleNamespace(content=SimpleNamespace(parts=[part]))],
                usage_metadata=meta,
            )

    class FakeImgModels:
        def generate_content(self, *, model, contents, config):
            part = SimpleNamespace(inline_data=SimpleNamespace(data=png_bytes, mime_type="image/png"))
            meta = SimpleNamespace(
                prompt_token_count=980,
                candidates_token_count=1680,
                thoughts_token_count=50,
                total_token_count=2710,
            )
            return SimpleNamespace(
                candidates=[SimpleNamespace(content=SimpleNamespace(parts=[part]))],
                usage_metadata=meta,
            )

    tts = GeminiTTSNarrator(
        client=SimpleNamespace(models=FakeTTSModels()),
        model="gemini-3.1-flash-tts-preview",
        system_instruction=DEFAULT_SYSTEM_INSTRUCTION,
    )
    tts.synthesize_to_wav("रात गहरी थी...", tmp_path / "s1.wav")
    assert tts.last_usage is not None
    assert tts.last_usage.usage_source == "api"
    assert tts.last_usage.input_tokens == 412
    assert tts.last_usage.output_tokens == 1875
    assert tts.last_usage.total_tokens == 2287

    img_gen = GeminiImageGenerator(
        client=SimpleNamespace(models=FakeImgModels()),
        model="gemini-3.1-flash-image",
    )
    img_gen.generate_scene_image(
        "Foggy corridor",
        tmp_path / "s1.png",
        story_name="आख़िरी कमरा",
        scene_number=1,
    )
    assert img_gen.last_usage is not None
    assert img_gen.last_usage.usage_source == "api"
    assert img_gen.last_usage.input_tokens == 980
    assert img_gen.last_usage.output_tokens == 1680
    assert img_gen.last_usage.thoughts_tokens == 50
    assert img_gen.last_usage.total_tokens == 2710


def test_parallel_audio_and_image_generation_and_dashboard_routes(tmp_path: Path):
    tts = SlowParallelTTSBackend(delay_sec=0.12)
    img_gen = SlowParallelImageBackend(delay_sec=0.12)
    settings = Settings(
        _env_file=None,
        tts_model="gemini-3.1-flash-tts-preview",
        image_model="gemini-3.1-flash-image",
        output_base_dir=tmp_path / "output",
        images_output_dir=tmp_path / "images_generated",
        thumbnails_output_dir=tmp_path / "thumbnails",
        logging_dir=tmp_path / "logging",
        video_fps=12,
        video_crossfade_seconds=0.2,
        inter_scene_pause_seconds=0.2,
        end_screen_duration_seconds=1.5,
        parallel_generation=True,
    )
    pipeline = StoryNarratorPipeline(settings=settings, tts_backend=tts, image_backend=img_gen)
    result = pipeline.run(STORY_FOR_DASHBOARD, now=datetime(2026, 12, 13, 17, 40, 0))

    # Verify audio and image tracks ran concurrently on different worker threads
    assert set(tts.thread_ids)
    assert set(img_gen.thread_ids)
    assert set(tts.thread_ids).isdisjoint(set(img_gen.thread_ids))

    # Verify timing & speedup telemetry
    assert result.usage is not None
    assert result.usage.timing.parallel_enabled is True
    assert result.usage.timing.estimated_time_saved_sec > 0.1

    # Verify audio & image token breakdowns include Scene 1, Scene 2, Ending Narration, End Screen, Thumbnail
    audio_entries = [e for e in result.usage.entries if e.modality == "audio"]
    image_entries = [e for e in result.usage.entries if e.modality == "image"]
    assert [e.stage_label for e in audio_entries] == ["Scene 1", "Scene 2", "Ending Narration"]
    assert [e.stage_label for e in image_entries] == ["Scene 1", "Scene 2", "End Screen", "Thumbnail"]

    # Verify image context window increases from Scene 1 (0 refs) to Scene 2 (1 ref)
    assert image_entries[0].context_window_tokens == 250
    assert image_entries[1].context_window_tokens == 650
    assert image_entries[1].reference_images_count == 1
    assert image_entries[3].stage_id == "thumbnail"
    assert image_entries[3].context_window_tokens == 1620

    assert result.usage.audio_input_tokens == 320 * 3
    assert result.usage.audio_output_tokens == 650 * 3
    assert result.usage.image_input_tokens == 250 + 650 + 1450 + 1620
    assert result.usage.image_output_tokens == 1680 * 4

    # Verify standalone dashboard.html created in output/[storyname_date]/
    assert result.dashboard_path is not None
    dash_file = Path(result.dashboard_path)
    assert dash_file.is_file()
    html = dash_file.read_text(encoding="utf-8")
    assert "Audio (TTS) Input vs Output Tokens" in html
    assert "Image Input vs Output Tokens" in html
    assert "Context Window Size Scene by Scene" in html
    assert "Ending Narration" in html
    assert "Thumbnail" in html
    assert "LLM CALLS: ENDED" in html
    assert "Total Tokens Used" in html
    assert "Total Cost Incurred (INR)" in html
    assert "Full Story Cost (INR)" in html
    assert "Cached (Prev Run)" in html

    # Verify FastAPI live dashboard, /api/fx, and /api/runs endpoints
    app = create_app(pipeline=pipeline, settings=settings)
    client = TestClient(app)

    r_fx = client.get("/api/fx")
    assert r_fx.status_code == 200
    assert r_fx.json()["usd_to_inr"] > 40.0

    r_runs = client.get("/api/runs")
    assert r_runs.status_code == 200
    runs = r_runs.json()
    assert len(runs) == 1
    run_id = runs[0]["run_id"]

    r_single = client.get(f"/api/runs/{run_id}")
    assert r_single.status_code == 200
    assert r_single.json()["story_name"] == "आख़िरी कमरा"

    r_dash = client.get("/dashboard")
    assert r_dash.status_code == 200
    assert "text/html" in r_dash.headers["content-type"]
    assert "StoryNarrator Usage Dashboard" in r_dash.text
    assert "<title>आख़िरी कमरा — StoryNarrator Usage Dashboard</title>" in r_dash.text
    assert '<span id="dashboardTitle">आख़िरी कमरा</span>' in r_dash.text

    # Requesting a dashboard for a brand-new story (not yet written to output/)
    # must open a new dashboard titled with that story rather than falling back to the old story
    r_new = client.get(
        "/dashboard",
        params={"run_id": "नई_हवेली_2026-12-14", "story_name": "नई हवेली"},
    )
    assert r_new.status_code == 200
    assert "<title>नई हवेली — StoryNarrator Usage Dashboard</title>" in r_new.text
    assert '<span id="dashboardTitle">नई हवेली</span>' in r_new.text
    assert '"pinned_run_id": "नई_हवेली_2026-12-14"' in r_new.text
    assert '"expected_story_name": "नई हवेली"' in r_new.text
