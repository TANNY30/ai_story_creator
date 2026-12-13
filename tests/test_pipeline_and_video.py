"""End-to-end tests for pipeline orchestration, real FFmpeg video stitching, and FastAPI service."""

from __future__ import annotations

import json
import math
import struct
from datetime import datetime
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from story_narrator.api import create_app
from story_narrator.config import Settings
from story_narrator.models import GenerationOptions
from story_narrator.pipeline import StoryNarratorPipeline, build_output_dir
from story_narrator.tts import save_audio_bytes_as_wav


class FakeTTSBackend:
    """Offline TTS backend producing deterministic 24kHz WAV tones."""

    def __init__(self, duration_per_call: float = 1.5) -> None:
        self.duration_per_call = duration_per_call
        self.calls: list[dict] = []

    def synthesize_to_wav(
        self,
        text: str,
        output_path: Path,
        *,
        story_name: str | None = None,
        include_story_name: bool = False,
    ) -> float:
        self.calls.append(
            {
                "text": text,
                "story_name": story_name,
                "include_story_name": include_story_name,
            }
        )
        rate = 24000
        n_samples = int(self.duration_per_call * rate)
        freq = 180.0 + 40.0 * len(self.calls)
        samples = [int(8000 * math.sin(2.0 * math.pi * freq * i / rate)) for i in range(n_samples)]
        pcm = struct.pack(f"<{n_samples}h", *samples)
        return save_audio_bytes_as_wav(pcm, output_path, mime_type=f"audio/L16;codec=pcm;rate={rate}")


class FakeImageBackend:
    """Offline image backend producing distinct 16:9 PNG frames."""

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.end_screen_calls: list[dict] = []
        self.thumbnail_calls: list[dict] = []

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
        self.calls.append(
            {
                "visual_prompt": visual_prompt,
                "scene_number": scene_number,
                "target_dimensions": target_dimensions,
                "previous_scene_numbers": [r.scene_number for r in (previous_images or [])],
                "previous_image_paths_exist": [r.image_path.is_file() for r in (previous_images or [])],
                "story_visual_guidance": story_visual_guidance,
            }
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        palette = [(18, 22, 42), (42, 16, 26), (14, 34, 28)]
        color = palette[(scene_number - 1) % len(palette)]
        img = Image.new("RGB", target_dimensions, color=color)
        draw = ImageDraw.Draw(img)
        draw.rectangle(
            [80, 80, target_dimensions[0] - 80, target_dimensions[1] - 80],
            outline=(180, 40, 40),
            width=6,
        )
        img.save(output_path, format="PNG")
        return output_path

    def generate_end_screen(
        self,
        story_name: str,
        output_path: Path,
        *,
        reference_template_path: Path | None = None,
        story_scene_images=None,
        target_dimensions: tuple[int, int] = (1920, 1080),
    ) -> Path:
        self.end_screen_calls.append(
            {
                "story_name": story_name,
                "reference_template_exists": bool(reference_template_path and reference_template_path.is_file()),
                "story_scene_numbers": [r.scene_number for r in (story_scene_images or [])],
                "target_dimensions": target_dimensions,
            }
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        img = Image.new("RGB", target_dimensions, color=(30, 8, 14))
        draw = ImageDraw.Draw(img)
        draw.rectangle(
            [60, target_dimensions[1] // 2, target_dimensions[0] // 3, target_dimensions[1] - 120],
            outline=(220, 20, 20),
            width=8,
        )
        img.save(output_path, format="PNG")
        return output_path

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
        self.thumbnail_calls.append(
            {
                "story_name": story_name,
                "reference_template_exists": bool(reference_template_path and reference_template_path.is_file()),
                "story_scene_numbers": [r.scene_number for r in (story_scene_images or [])],
                "has_thumbnail_spec": thumbnail_spec is not None,
                "target_dimensions": target_dimensions,
            }
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        img = Image.new("RGB", target_dimensions, color=(12, 18, 36))
        img.save(output_path, format="PNG")
        return output_path


SHORT_STORY = """Story Name : रात की दस्तक
नीचे वॉइसओवर के लिए देवनागरी विराम-चिह्नों, संवादों, पूर्ण विराम और नाटकीय ठहरावों के साथ स्क्रिप्ट दी गई है। Visual और SFX निर्देश केवल एडिटिंग के लिए हैं; उन्हें वॉइसओवर में न पढ़ें।

Scene 1 - सूना कमरा
00:00–00:02 [image to be displayed for this period]
Narration:
कमरे की बत्ती अचानक बुझ गई... और दीवार पर एक लंबी परछाईं उभरी।

Visual — Image : Dimly lit old bedroom in India, sudden darkness with a long eerie shadow across the wall.
SFX: Electric bulb pop and eerie silence.
—————

Scene 2 - खुली खिड़की
00:02–00:04 [image to be displayed for this period]
Narration:
खिड़की अपने आप खुल गई... बाहर कोई धीमे-धीमे हँस रहा था।

Visual — Image : Old wooden window swinging open into thick midnight fog, pale moonlight spilling inside.
SFX: Creaking window and distant eerie whisper.
—————

Ending narration
उस रात के बाद उस घर में फिर कोई नहीं रुका...
"""


def test_build_output_dir_uses_storyname_date(tmp_path: Path):
    dt = datetime(2026, 12, 13, 16, 0, 0)
    out = build_output_dir(tmp_path / "output", "Andheri Haveli: Part 1", now=dt)
    assert out == tmp_path / "output" / "Andheri_Haveli_Part_1_2026-12-13"


def test_end_to_end_pipeline_creates_real_mp4_in_storyname_date_dir(tmp_path: Path):
    tts = FakeTTSBackend(duration_per_call=1.5)
    img_gen = FakeImageBackend()
    settings = Settings(
        _env_file=None,
        tts_model="gemini-3.1-flash-tts-preview",
        image_model="gemini-3.1-flash-image",
        output_base_dir=tmp_path / "output",
        images_output_dir=tmp_path / "images_generated",
        thumbnails_output_dir=tmp_path / "thumbnails",
        logging_dir=tmp_path / "logging",
        video_resolution="1080p",
        video_fps=12,
        video_crossfade_seconds=0.3,
        inter_scene_pause_seconds=0.5,
        end_screen_duration_seconds=2.5,
    )
    pipeline = StoryNarratorPipeline(
        settings=settings,
        tts_backend=tts,
        image_backend=img_gen,
    )

    dt = datetime(2026, 12, 13, 16, 5, 0)
    result = pipeline.run(SHORT_STORY, now=dt)

    expected_dir = tmp_path / "output" / "रात_की_दस्तक_2026-12-13"
    expected_images_dir = tmp_path / "images_generated" / "रात_की_दस्तक_2026-12-13"
    expected_thumbnails_dir = tmp_path / "thumbnails" / "रात_की_दस्तक_2026-12-13"
    assert Path(result.output_dir) == expected_dir.resolve()
    assert Path(result.images_dir) == expected_images_dir.resolve()
    assert (expected_images_dir / "scene_01.png").is_file()
    assert (expected_images_dir / "scene_02.png").is_file()
    assert (expected_images_dir / "end_screen.png").is_file()
    assert (expected_thumbnails_dir / "thumbnail.png").is_file()
    assert result.end_screen_path == str((expected_images_dir / "end_screen.png").resolve())
    assert result.thumbnail_path == str((expected_thumbnails_dir / "thumbnail.png").resolve())
    assert len(img_gen.end_screen_calls) == 1
    assert img_gen.end_screen_calls[0]["story_name"] == "रात की दस्तक"
    assert img_gen.end_screen_calls[0]["reference_template_exists"] is True
    assert img_gen.end_screen_calls[0]["story_scene_numbers"] == [1, 2]
    assert len(img_gen.thumbnail_calls) == 1
    assert img_gen.thumbnail_calls[0]["reference_template_exists"] is True
    assert not (expected_dir / "images").exists()
    assert Path(result.video_path).is_file()
    assert Path(result.video_path).stat().st_size > 1000
    assert Path(result.narration_audio_path).is_file()
    assert Path(result.manifest_path).is_file()

    # Story name announced ONLY at the start (first TTS call)
    assert len(tts.calls) == 3  # Scene 1, Scene 2, Ending
    assert tts.calls[0]["include_story_name"] is True
    assert tts.calls[1]["include_story_name"] is False
    assert tts.calls[2]["include_story_name"] is False
    # Visual & SFX must never be passed to TTS
    for call in tts.calls:
        assert "Visual" not in call["text"]
        assert "SFX" not in call["text"]

    # Images generated at exact 16:9 1080p dimensions with previous-scene visual continuity
    assert len(img_gen.calls) == 2
    assert all(c["target_dimensions"] == (1920, 1080) for c in img_gen.calls)
    assert img_gen.calls[0]["previous_scene_numbers"] == []
    assert img_gen.calls[1]["previous_scene_numbers"] == [1]
    assert img_gen.calls[1]["previous_image_paths_exist"] == [True]
    assert result.scenes[0].reference_scene_numbers == []
    assert result.scenes[1].reference_scene_numbers == [1]

    # Audio is 3*1.5 + 2*0.5 = 5.5s, which exceeds scripted 4.0s -> last scene extended so audio isn't cut off
    assert result.total_video_duration_sec >= result.total_audio_duration_sec

    # Manifest preserves SFX cues cleanly
    manifest = json.loads(Path(result.manifest_path).read_text(encoding="utf-8"))
    assert len(manifest["sfx_cues"]) == 2
    assert "Electric bulb pop" in manifest["sfx_cues"][0]["sfx"]


def test_end_to_end_pipeline_audio_sync_and_sfx_mixing(tmp_path: Path):
    tts = FakeTTSBackend(duration_per_call=1.2)
    img_gen = FakeImageBackend()

    # Create an optional local SFX file for scene 1
    sfx_dir = tmp_path / "sfx"
    sfx_dir.mkdir()
    rate = 24000
    sfx_pcm = struct.pack(f"<{rate}h", *[int(3000 * math.sin(2 * math.pi * 90 * i / rate)) for i in range(rate)])
    save_audio_bytes_as_wav(sfx_pcm, sfx_dir / "scene_01.wav", mime_type=f"audio/L16;codec=pcm;rate={rate}")

    settings = Settings(
        _env_file=None,
        tts_model="gemini-3.1-flash-tts-preview",
        image_model="gemini-3.1-flash-image",
        output_base_dir=tmp_path / "output",
        images_output_dir=tmp_path / "images_generated",
        thumbnails_output_dir=tmp_path / "thumbnails",
        logging_dir=tmp_path / "logging",
        video_fps=12,
        video_crossfade_seconds=0.0,
        inter_scene_pause_seconds=0.3,
    )
    pipeline = StoryNarratorPipeline(
        settings=settings,
        tts_backend=tts,
        image_backend=img_gen,
    )

    result = pipeline.run(
        SHORT_STORY,
        options=GenerationOptions(
            sync_mode="audio_sync",
            video_resolution="1080p",
            sfx_dir=str(sfx_dir),
        ),
        now=datetime(2026, 12, 13, 16, 10, 0),
    )

    assert result.sync_mode == "audio_sync"
    assert Path(result.video_path).is_file()
    assert Path(result.video_path).stat().st_size > 1000


def test_fastapi_service_endpoints(tmp_path: Path):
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
    )
    pipeline = StoryNarratorPipeline(
        settings=settings,
        tts_backend=FakeTTSBackend(duration_per_call=1.0),
        image_backend=FakeImageBackend(),
    )
    app = create_app(pipeline=pipeline, settings=settings)
    client = TestClient(app)

    # /health
    r_health = client.get("/health")
    assert r_health.status_code == 200
    body = r_health.json()
    assert body["tts_model"] == "gemini-3.1-flash-tts-preview"
    assert body["tts_voice"] == "Algenib"
    assert body["ffmpeg_available"] is True

    # /parse
    r_parse = client.post("/parse", json={"story_text": SHORT_STORY})
    assert r_parse.status_code == 200
    assert r_parse.json()["story_name"] == "रात की दस्तक"
    assert len(r_parse.json()["scenes"]) == 2

    # /generate (sync)
    r_gen = client.post("/generate", json={"story_text": SHORT_STORY, "async_mode": False})
    assert r_gen.status_code == 200
    gen_data = r_gen.json()
    assert Path(gen_data["video_path"]).is_file()

    # /generate (async) + /jobs/{job_id}
    r_async = client.post("/generate", json={"story_text": SHORT_STORY, "async_mode": True})
    assert r_async.status_code == 202
    job_id = r_async.json()["job_id"]
    r_job = client.get(f"/jobs/{job_id}")
    assert r_job.status_code == 200
    assert r_job.json()["status"] == "completed"
    assert Path(r_job.json()["result"]["video_path"]).is_file()


def test_default_root_input_story_file_used_by_cli_and_api(tmp_path: Path):
    from story_narrator.cli import main as cli_main

    # Verify actual root input_story.txt exists
    root_input = Path(__file__).resolve().parent.parent / "input_story.txt"
    assert root_input.is_file()

    # Point settings at a temp input_story.txt to verify CLI (no args) & API (empty body) read it automatically
    custom_input = tmp_path / "input_story.txt"
    custom_input.write_text(SHORT_STORY, encoding="utf-8")

    settings = Settings(
        _env_file=None,
        tts_model="gemini-3.1-flash-tts-preview",
        image_model="gemini-3.1-flash-image",
        input_story_file=custom_input,
        output_base_dir=tmp_path / "output",
        images_output_dir=tmp_path / "images_generated",
        thumbnails_output_dir=tmp_path / "thumbnails",
        logging_dir=tmp_path / "logging",
        video_fps=12,
        video_crossfade_seconds=0.2,
        inter_scene_pause_seconds=0.2,
    )
    pipeline = StoryNarratorPipeline(
        settings=settings,
        tts_backend=FakeTTSBackend(duration_per_call=1.0),
        image_backend=FakeImageBackend(),
    )

    # CLI with no args reads input_story_file and runs generate
    exit_code = cli_main([], pipeline=pipeline, settings=settings)
    assert exit_code == 0

    # FastAPI /parse and /generate with empty body read input_story_file automatically
    app = create_app(pipeline=pipeline, settings=settings)
    client = TestClient(app)

    r_parse = client.post("/parse", json={})
    assert r_parse.status_code == 200
    assert r_parse.json()["story_name"] == "रात की दस्तक"

    r_gen = client.post("/generate", json={})
    assert r_gen.status_code == 200
    assert Path(r_gen.json()["video_path"]).is_file()


def test_pipeline_finds_story_folder_reuses_existing_images_and_preserves_other_stories(tmp_path: Path):
    # Pre-populate another story's images (must never be touched)
    other_story_dir = tmp_path / "images_generated" / "दूसरी_कहानी_2026-12-01"
    other_story_dir.mkdir(parents=True)
    other_img = other_story_dir / "scene_01.png"
    Image.new("RGB", (1920, 1080), color=(99, 0, 0)).save(other_img, format="PNG")

    # Pre-populate an earlier-date folder for THIS story with scene_01.png already generated
    existing_story_dir = tmp_path / "images_generated" / "रात_की_दस्तक_2026-12-10"
    existing_story_dir.mkdir(parents=True)
    preexisting_s1 = existing_story_dir / "scene_01.png"
    Image.new("RGB", (1920, 1080), color=(10, 50, 10)).save(preexisting_s1, format="PNG")

    tts = FakeTTSBackend(duration_per_call=1.0)
    img_gen = FakeImageBackend()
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
    )
    pipeline = StoryNarratorPipeline(settings=settings, tts_backend=tts, image_backend=img_gen)

    # Run on a later date -> should resolve existing folder by story name, reuse scene_01.png,
    # generate only missing scene_02.png (conditioned on reused scene_01.png!), and preserve other_story_dir
    result = pipeline.run(SHORT_STORY, now=datetime(2026, 12, 13, 18, 0, 0))

    assert Path(result.images_dir) == existing_story_dir.resolve()
    assert other_img.is_file()
    # Only Scene 2 should have triggered generate_scene_image; Scene 1 was reused!
    assert [c["scene_number"] for c in img_gen.calls] == [2]
    assert img_gen.calls[0]["previous_scene_numbers"] == [1]
    assert img_gen.calls[0]["previous_image_paths_exist"] == [True]
    assert (existing_story_dir / "scene_02.png").is_file()
    assert (existing_story_dir / "end_screen.png").is_file()

    # Scene 1 image entry recorded as cached AND preserves estimated prior-run tokens for full-story telemetry
    assert result.usage is not None
    s1_img_entry = next(e for e in result.usage.entries if e.modality == "image" and e.stage_id == "scene_01")
    assert s1_img_entry.usage_source == "cached"
    assert s1_img_entry.is_cached is True
    assert s1_img_entry.total_tokens > 0
    assert result.usage.cached_tokens_previous_run >= s1_img_entry.total_tokens

    # With regenerate_images=True, both scenes regenerate into the same story folder,
    # while existing scene audio WAVs are reused (0 new TTS calls!) unless regenerate_audio=True
    tts2 = FakeTTSBackend(1.0)
    img_gen2 = FakeImageBackend()
    pipeline2 = StoryNarratorPipeline(settings=settings, tts_backend=tts2, image_backend=img_gen2)
    pipeline2.run(SHORT_STORY, options=GenerationOptions(regenerate_images=True), now=datetime(2026, 12, 13, 18, 5, 0))
    assert [c["scene_number"] for c in img_gen2.calls] == [1, 2]
    assert len(tts2.calls) == 0
    assert other_img.is_file()
