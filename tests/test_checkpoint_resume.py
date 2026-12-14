"""End-to-end tests for checkpoint persistence under logging/ and resume after mid-run failure."""

from __future__ import annotations

import json
import math
import struct
from datetime import datetime
from pathlib import Path

import pytest
from PIL import Image

from story_narrator.checkpoint import CheckpointManager
from story_narrator.config import Settings
from story_narrator.models import GenerationOptions
from story_narrator.pipeline import StoryNarratorPipeline
from story_narrator.tts import save_audio_bytes_as_wav


THREE_SCENE_STORY = """चेकपॉइंट कहानी

Scene 1 — शुरुआत
00:00–00:02 | HookNarration:
पहला दृश्य शुरू हुआ...

Visual — Image 1: Foggy road at midnight.
SFX: Wind.

Scene 2 — मोड़
00:02–00:04 | MidNarration:
दूसरा दृश्य आगे बढ़ा...

Visual — Image 2: Old abandoned bus stop.
SFX: Thunder.

Scene 3 — अंत
00:04–00:06 | ClimaxNarration:
तीसरा दृश्य समाप्त हुआ...

Visual — Image 3: Ghost bus vanishing into fog.
SFX: Bell.

4. Ending narration — Subscribe CTA
शुभ रात्रि!
"""


class CountingTTSBackend:
    def __init__(self) -> None:
        self.called_texts: list[str] = []

    def synthesize_to_wav(
        self,
        text: str,
        output_path: Path,
        *,
        story_name: str | None = None,
        include_story_name: bool = False,
    ) -> float:
        self.called_texts.append(text)
        rate = 24000
        pcm = struct.pack(f"<{rate}h", *[int(3000 * math.sin(2 * math.pi * 220 * i / rate)) for i in range(rate)])
        return save_audio_bytes_as_wav(pcm, output_path, mime_type=f"audio/L16;codec=pcm;rate={rate}")


class FailOnScene3ImageBackend:
    """Fails on Scene 3 during Run 1 (simulating 429), succeeds when fail_scene_3=False."""

    def __init__(self, *, fail_scene_3: bool = False) -> None:
        self.fail_scene_3 = fail_scene_3
        self.generated_scenes: list[int] = []
        self.previous_refs_seen: dict[int, list[int]] = {}
        self.end_screen_count = 0
        self.thumbnail_count = 0

    def _save(self, path: Path, dims: tuple[int, int], color: tuple[int, int, int]) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", dims, color=color).save(path, format="PNG")
        return path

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
        if self.fail_scene_3 and scene_number == 3:
            raise RuntimeError("429 RESOURCE_EXHAUSTED on scene 3")
        self.generated_scenes.append(scene_number)
        self.previous_refs_seen[scene_number] = [r.scene_number for r in (previous_images or [])]
        return self._save(output_path, target_dimensions, (20 * scene_number, 10, 30))

    def generate_end_screen(
        self,
        story_name: str,
        output_path: Path,
        *,
        reference_template_path: Path | None = None,
        story_scene_images=None,
        target_dimensions: tuple[int, int] = (1920, 1080),
    ) -> Path:
        self.end_screen_count += 1
        return self._save(output_path, target_dimensions, (60, 10, 10))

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
        self.thumbnail_count += 1
        return self._save(output_path, target_dimensions, (10, 20, 60))


def test_checkpoint_persists_under_logging_and_resumes_from_scene_3(tmp_path: Path):
    logging_dir = tmp_path / "logging"
    settings = Settings(
        _env_file=None,
        tts_model="gemini-3.1-flash-tts-preview",
        image_model="gemini-3.1-flash-image",
        output_base_dir=tmp_path / "output",
        images_output_dir=tmp_path / "images_generated",
        thumbnails_output_dir=tmp_path / "thumbnails",
        logging_dir=logging_dir,
        video_fps=12,
        video_crossfade_seconds=0.2,
        inter_scene_pause_seconds=0.2,
        end_screen_duration_seconds=1.5,
    )

    # --- RUN 1: Fails on Scene 3 image (429), after Scenes 1-2 images & all audio complete ---
    tts1 = CountingTTSBackend()
    img1 = FailOnScene3ImageBackend(fail_scene_3=True)
    pipe1 = StoryNarratorPipeline(settings=settings, tts_backend=tts1, image_backend=img1)

    with pytest.raises(RuntimeError, match="429 RESOURCE_EXHAUSTED"):
        pipe1.run(THREE_SCENE_STORY, now=datetime(2026, 12, 13, 19, 15, 0))

    assert img1.generated_scenes == [1, 2]
    # Audio track completed all 4 segments even though image track failed at Scene 3
    assert len(tts1.called_texts) == 4

    # Verify checkpoint exists under logging/ with failed status and exact completed stages
    ckpt = CheckpointManager(logging_dir, "चेकपॉइंट कहानी")
    assert ckpt.checkpoint_path.is_file()
    ckpt_data = json.loads(ckpt.checkpoint_path.read_text(encoding="utf-8"))
    assert ckpt_data["status"] == "failed"
    assert "429 RESOURCE_EXHAUSTED" in ckpt_data["last_error"]
    assert sorted(ckpt_data["completed_images"].keys()) == ["scene_01", "scene_02"]
    assert sorted(ckpt_data["completed_audio"].keys()) == [
        "ending_narration",
        "scene_01",
        "scene_02",
        "scene_03",
    ]
    # Partial run also saved its manifest & story-titled dashboard.html so resuming reopens it
    partial_out_dir = Path(ckpt_data["output_dir"])
    partial_dash = partial_out_dir / "dashboard.html"
    assert partial_dash.is_file()
    partial_dash_html = partial_dash.read_text(encoding="utf-8")
    assert "<title>चेकपॉइंट कहानी — StoryNarrator Usage Dashboard</title>" in partial_dash_html
    assert "LLM CALLS: FAILED" in partial_dash_html

    # Verify seeding cached usage from checkpoint pre-populates completed stages with zero duplicates
    seeded = pipe1._seed_cached_usage_from_checkpoint(
        ckpt, regenerate_audio=False, regenerate_images=False
    )
    assert len(seeded) == 6  # 4 completed audio + 2 completed images
    assert all(e.is_cached and e.usage_source == "cached" and e.total_tokens > 0 for e in seeded)

    # --- RUN 2: Resumes cleanly from Scene 3 without repeating Scenes 1-2 or any audio ---
    tts2 = CountingTTSBackend()
    img2 = FailOnScene3ImageBackend(fail_scene_3=False)
    pipe2 = StoryNarratorPipeline(settings=settings, tts_backend=tts2, image_backend=img2)

    result = pipe2.run(THREE_SCENE_STORY, now=datetime(2026, 12, 14, 10, 0, 0))

    # ZERO audio calls repeated; ONLY Scene 3 image + End Screen + Thumbnail generated!
    assert tts2.called_texts == []
    assert img2.generated_scenes == [3]
    # Scene 3 STILL received reused Scenes 1 & 2 as visual continuity references!
    assert img2.previous_refs_seen[3] == [1, 2]
    assert img2.end_screen_count == 1
    assert img2.thumbnail_count == 1
    assert Path(result.video_path).is_file()

    # Checkpoint now marked completed
    ckpt_after = json.loads(ckpt.checkpoint_path.read_text(encoding="utf-8"))
    assert ckpt_after["status"] == "completed"
    assert ckpt_after["last_error"] is None
    assert sorted(ckpt_after["completed_images"].keys()) == [
        "end_screen",
        "scene_01",
        "scene_02",
        "scene_03",
        "thumbnail",
    ]

    # Verify full-story telemetry preserves prior-run token counts on cached stages AND marks LLM CALLS ENDED
    assert result.usage is not None
    assert result.usage.cached_tokens_previous_run > 0
    assert result.usage.new_tokens_this_run > 0
    assert result.usage.grand_total_tokens == (
        result.usage.cached_tokens_previous_run + result.usage.new_tokens_this_run
    )
    s1_img_after = next(e for e in result.usage.entries if e.modality == "image" and e.stage_id == "scene_01")
    assert s1_img_after.is_cached is True
    assert s1_img_after.total_tokens > 0

    manifest_data = json.loads(Path(result.manifest_path).read_text(encoding="utf-8"))
    assert manifest_data["llm_status"] == "ENDED"
    assert manifest_data["llm_calls_ended"] is True
    assert manifest_data["usd_to_inr_rate"] > 40.0

    # --- RUN 3 with --fresh (reset_checkpoint=True): regenerates everything from Scene 1 ---
    tts3 = CountingTTSBackend()
    img3 = FailOnScene3ImageBackend(fail_scene_3=False)
    pipe3 = StoryNarratorPipeline(settings=settings, tts_backend=tts3, image_backend=img3)

    pipe3.run(
        THREE_SCENE_STORY,
        options=GenerationOptions(reset_checkpoint=True),
        now=datetime(2026, 12, 14, 11, 0, 0),
    )
    assert len(tts3.called_texts) == 4
    assert img3.generated_scenes == [1, 2, 3]
