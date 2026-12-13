"""Unit tests for TTS utilities, image normalization, and Gemini SDK integration."""

from __future__ import annotations

import io
import math
import struct
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from story_narrator.config import DEFAULT_SYSTEM_INSTRUCTION
from story_narrator.images import (
    GeminiImageGenerator,
    ReferenceSceneImage,
    build_gemini_image_contents,
    build_image_prompt,
    normalize_and_save_16_9_image,
    select_reference_images,
)
from story_narrator.tts import (
    GeminiTTSNarrator,
    build_tts_prompt,
    concatenate_wav_files,
    get_wav_duration,
    save_audio_bytes_as_wav,
    split_text_for_tts,
)


def _make_pcm_sine(duration_sec: float, rate: int = 24000, freq: float = 220.0) -> bytes:
    n_samples = int(duration_sec * rate)
    samples = [
        int(12000 * math.sin(2.0 * math.pi * freq * i / rate))
        for i in range(n_samples)
    ]
    return struct.pack(f"<{n_samples}h", *samples)


def test_build_tts_prompt_prepends_story_name_once():
    prompt = build_tts_prompt(
        "रात के दो बजे थे...",
        DEFAULT_SYSTEM_INSTRUCTION,
        story_name="आख़िरी स्टेशन",
        include_story_name=True,
    )
    assert DEFAULT_SYSTEM_INSTRUCTION in prompt
    assert "#### TRANSCRIPT\nआख़िरी स्टेशन...\n\nरात के दो बजे थे..." in prompt

    # If story name already opens the narration, do not duplicate it
    prompt_dup = build_tts_prompt(
        "आख़िरी स्टेशन... रात के दो बजे थे।",
        DEFAULT_SYSTEM_INSTRUCTION,
        story_name="आख़िरी स्टेशन",
        include_story_name=True,
    )
    assert prompt_dup.count("आख़िरी स्टेशन") == 1


def test_save_raw_pcm_and_concatenate_wav(tmp_path: Path):
    pcm1 = _make_pcm_sine(0.5, rate=24000)
    pcm2 = _make_pcm_sine(0.75, rate=24000)

    w1 = tmp_path / "s1.wav"
    w2 = tmp_path / "s2.wav"
    out = tmp_path / "merged.wav"

    d1 = save_audio_bytes_as_wav(pcm1, w1, mime_type="audio/L16;codec=pcm;rate=24000")
    d2 = save_audio_bytes_as_wav(pcm2, w2, mime_type="audio/L16;codec=pcm;rate=24000")
    assert abs(d1 - 0.5) < 0.01
    assert abs(d2 - 0.75) < 0.01

    # Also verify already-wrapped RIFF WAV bytes pass through untouched
    w1_copy = tmp_path / "s1_copy.wav"
    d1_copy = save_audio_bytes_as_wav(w1.read_bytes(), w1_copy, mime_type="audio/wav")
    assert abs(d1_copy - 0.5) < 0.01

    total = concatenate_wav_files([w1, w2], out, pause_seconds=0.5)
    assert abs(total - 1.75) < 0.02
    assert abs(get_wav_duration(out) - 1.75) < 0.02


def test_split_text_for_tts_respects_devanagari_boundaries():
    long_text = "यह एक भयानक रात थी। " * 250
    chunks = split_text_for_tts(long_text, max_chars=400)
    assert len(chunks) > 5
    assert all(len(c) <= 400 for c in chunks)


def test_normalize_and_save_16_9_image_1080p_and_2k(tmp_path: Path):
    # Start with a non-16:9 image (square 512x512)
    buf = io.BytesIO()
    Image.new("RGB", (512, 512), color=(20, 10, 30)).save(buf, format="PNG")
    raw = buf.getvalue()

    p1080 = normalize_and_save_16_9_image(raw, tmp_path / "1080p.png", (1920, 1080))
    p2k = normalize_and_save_16_9_image(raw, tmp_path / "2k.png", (2560, 1440))

    with Image.open(p1080) as im:
        assert im.size == (1920, 1080)
    with Image.open(p2k) as im:
        assert im.size == (2560, 1440)


def test_gemini_tts_narrator_passes_expected_model_and_algenib_voice(tmp_path: Path, monkeypatch):
    captured = {}
    pcm = _make_pcm_sine(0.4, rate=24000)

    class FakeModels:
        def generate_content(self, *, model, contents, config):
            captured["model"] = model
            captured["contents"] = contents
            captured["config"] = config
            part = SimpleNamespace(
                inline_data=SimpleNamespace(data=pcm, mime_type="audio/L16;codec=pcm;rate=24000")
            )
            return SimpleNamespace(candidates=[SimpleNamespace(content=SimpleNamespace(parts=[part]))])

    monkeypatch.setattr("story_narrator.tts.genai.Client", lambda api_key: SimpleNamespace(models=FakeModels()))

    narrator = GeminiTTSNarrator(
        api_key="test-key",
        model="gemini-3.1-flash-tts-preview",
        voice_name="Algenib",
        system_instruction=DEFAULT_SYSTEM_INSTRUCTION,
    )
    out_wav = tmp_path / "scene_01.wav"
    dur = narrator.synthesize_to_wav(
        "सन्नाटा था...",
        out_wav,
        story_name="आख़िरी स्टेशन",
        include_story_name=True,
    )

    assert captured["model"] == "gemini-3.1-flash-tts-preview"
    assert captured["config"].response_modalities == ["AUDIO"]
    assert captured["config"].speech_config.voice_config.prebuilt_voice_config.voice_name == "Algenib"
    assert "आख़िरी स्टेशन" in captured["contents"]
    assert abs(dur - 0.4) < 0.02
    assert out_wav.exists()


def test_gemini_image_generator_passes_16_9_and_2k(tmp_path: Path, monkeypatch):
    captured = {}
    buf = io.BytesIO()
    Image.new("RGB", (640, 360), color=(5, 5, 15)).save(buf, format="PNG")
    png_bytes = buf.getvalue()

    class FakeModels:
        def generate_content(self, *, model, contents, config):
            captured["model"] = model
            captured["contents"] = contents
            captured["config"] = config
            part = SimpleNamespace(inline_data=SimpleNamespace(data=png_bytes, mime_type="image/png"))
            return SimpleNamespace(candidates=[SimpleNamespace(content=SimpleNamespace(parts=[part]))])

    monkeypatch.setattr("story_narrator.images.genai.Client", lambda api_key: SimpleNamespace(models=FakeModels()))

    gen = GeminiImageGenerator(
        api_key="test-key",
        model="gemini-3.1-flash-image",
        image_size="2K",
    )
    out_png = tmp_path / "scene_01.png"
    gen.generate_scene_image(
        "Foggy Indian railway station at midnight",
        out_png,
        story_name="आख़िरी स्टेशन",
        scene_number=1,
        target_dimensions=(1920, 1080),
    )

    assert captured["model"] == "gemini-3.1-flash-image"
    assert captured["config"].response_modalities == ["IMAGE"]
    assert captured["config"].image_config.aspect_ratio == "16:9"
    assert captured["config"].image_config.image_size == "2K"
    assert "Foggy Indian railway station" in build_image_prompt(
        "Foggy Indian railway station", story_name="X", scene_number=1
    )
    with Image.open(out_png) as im:
        assert im.size == (1920, 1080)


def test_select_reference_images_windowing(tmp_path: Path):
    refs = [
        ReferenceSceneImage(
            scene_number=i,
            scene_title=f"Title {i}",
            visual_prompt=f"Visual {i}",
            image_path=tmp_path / f"s{i}.png",
        )
        for i in range(1, 6)
    ]

    assert select_reference_images(refs, window=0) == []
    assert [r.scene_number for r in select_reference_images(refs[:2], window=3)] == [1, 2]
    assert [r.scene_number for r in select_reference_images(refs[:3], window=3)] == [1, 2, 3]
    # Window=3 over 5 scenes keeps Scene 1 anchor + most recent 2 scenes (4, 5)
    assert [r.scene_number for r in select_reference_images(refs, window=3)] == [1, 4, 5]
    assert [r.scene_number for r in select_reference_images(refs, window=1)] == [5]


def test_gemini_image_generator_passes_previous_scene_images_as_multimodal_context(tmp_path: Path, monkeypatch):
    calls: list[dict] = []
    buf = io.BytesIO()
    Image.new("RGB", (640, 360), color=(15, 10, 25)).save(buf, format="PNG")
    png_bytes = buf.getvalue()

    class FakeModels:
        def generate_content(self, *, model, contents, config):
            calls.append({"model": model, "contents": contents, "config": config})
            part = SimpleNamespace(inline_data=SimpleNamespace(data=png_bytes, mime_type="image/png"))
            return SimpleNamespace(candidates=[SimpleNamespace(content=SimpleNamespace(parts=[part]))])

    monkeypatch.setattr("story_narrator.images.genai.Client", lambda api_key: SimpleNamespace(models=FakeModels()))

    gen = GeminiImageGenerator(
        api_key="test-key",
        model="gemini-3.1-flash-image-preview",
        image_size="2K",
    )

    # Scene 1: no previous references -> single text prompt
    s1_path = tmp_path / "scene_01.png"
    gen.generate_scene_image(
        "Foggy Indian railway station at midnight",
        s1_path,
        story_name="आख़िरी स्टेशन",
        scene_number=1,
        scene_title="प्लेटफॉर्म",
        target_dimensions=(1920, 1080),
        previous_images=[],
    )
    assert len(calls[0]["contents"]) == 1
    assert isinstance(calls[0]["contents"][0], str)

    # Scene 2: receives Scene 1's image bytes + visual continuity prompt
    s2_path = tmp_path / "scene_02.png"
    ref1 = ReferenceSceneImage(
        scene_number=1,
        scene_title="प्लेटफॉर्म",
        visual_prompt="Foggy Indian railway station at midnight",
        image_path=s1_path,
    )
    gen.generate_scene_image(
        "Shadowy figure on iron bench at the same foggy station",
        s2_path,
        story_name="आख़िरी स्टेशन",
        scene_number=2,
        scene_title="बेंच",
        target_dimensions=(1920, 1080),
        previous_images=[ref1],
    )

    s2_contents = calls[1]["contents"]
    # Expected structure: intro text, Scene 1 caption, Scene 1 image Part, Scene 2 main prompt
    assert len(s2_contents) == 4
    image_parts = [p for p in s2_contents if not isinstance(p, str)]
    assert len(image_parts) == 1
    assert image_parts[0].inline_data.mime_type == "image/jpeg"
    assert len(image_parts[0].inline_data.data) > 100
    assert "Visual continuity rules" in s2_contents[-1]
    assert "Shadowy figure on iron bench" in s2_contents[-1]

    # Helper check with multiple references
    multi_contents = build_gemini_image_contents(
        "Empty train seat turning cold",
        story_name="आख़िरी स्टेशन",
        scene_number=3,
        previous_images=[
            ref1,
            ReferenceSceneImage(
                scene_number=2,
                scene_title="बेंच",
                visual_prompt="Shadowy figure on iron bench",
                image_path=s2_path,
            ),
        ],
    )
    assert len([p for p in multi_contents if not isinstance(p, str)]) == 2


def test_gemini_end_screen_uses_reference_template_and_story_name(tmp_path: Path, monkeypatch):
    captured = {}
    buf = io.BytesIO()
    Image.new("RGB", (640, 360), color=(25, 5, 10)).save(buf, format="PNG")
    png_bytes = buf.getvalue()

    class FakeModels:
        def generate_content(self, *, model, contents, config):
            captured["model"] = model
            captured["contents"] = contents
            captured["config"] = config
            part = SimpleNamespace(inline_data=SimpleNamespace(data=png_bytes, mime_type="image/png"))
            return SimpleNamespace(candidates=[SimpleNamespace(content=SimpleNamespace(parts=[part]))])

    monkeypatch.setattr("story_narrator.images.genai.Client", lambda api_key: SimpleNamespace(models=FakeModels()))

    template_path = Path(__file__).resolve().parent.parent / "assets" / "end_screen_reference.jpg"
    assert template_path.is_file()

    scene1_path = tmp_path / "scene_01.png"
    scene1_path.write_bytes(png_bytes)
    ref1 = ReferenceSceneImage(
        scene_number=1,
        scene_title="प्लेटफॉर्म",
        visual_prompt="Foggy railway station",
        image_path=scene1_path,
    )

    gen = GeminiImageGenerator(
        api_key="test-key",
        model="gemini-3.1-flash-image-preview",
        image_size="2K",
    )
    out_end = tmp_path / "end_screen.png"
    gen.generate_end_screen(
        "आख़िरी स्टेशन",
        out_end,
        reference_template_path=template_path,
        story_scene_images=[ref1],
        target_dimensions=(1920, 1080),
    )

    image_parts = [p for p in captured["contents"] if not isinstance(p, str)]
    # Template image + Scene 1 reference image
    assert len(image_parts) == 2
    final_prompt = captured["contents"][-1]
    assert "हॉरर सीरीज़" in final_prompt
    assert "LIKE &" in final_prompt
    assert "SUBSCRIBE" in final_prompt
    assert "blood dripping" in final_prompt
    assert "आख़िरी स्टेशन" in final_prompt
    assert "LEFT BLOODIED WINDOW" in final_prompt
    assert "RIGHT BLOODIED WINDOW" in final_prompt
    with Image.open(out_end) as im:
        assert im.size == (1920, 1080)


def test_gemini_thumbnail_uses_reference_template_and_script_spec(tmp_path: Path, monkeypatch):
    from story_narrator.models import ThumbnailSpec

    captured = {}
    buf = io.BytesIO()
    Image.new("RGB", (640, 360), color=(10, 15, 35)).save(buf, format="PNG")
    png_bytes = buf.getvalue()

    class FakeModels:
        def generate_content(self, *, model, contents, config):
            captured["model"] = model
            captured["contents"] = contents
            captured["config"] = config
            part = SimpleNamespace(inline_data=SimpleNamespace(data=png_bytes, mime_type="image/png"))
            return SimpleNamespace(candidates=[SimpleNamespace(content=SimpleNamespace(parts=[part]))])

    monkeypatch.setattr("story_narrator.images.genai.Client", lambda api_key: SimpleNamespace(models=FakeModels()))

    template_path = Path(__file__).resolve().parent.parent / "assets" / "thumbnail_reference.jpg"
    assert template_path.is_file()

    scene1_path = tmp_path / "scene_01.png"
    scene1_path.write_bytes(png_bytes)
    ref1 = ReferenceSceneImage(
        scene_number=1,
        scene_title="सुनसान बस स्टॉप",
        visual_prompt="Foggy mountain bus stop",
        image_path=scene1_path,
    )

    spec = ThumbnailSpec(
        raw_instructions="The thumbnail's main visual is a terrified कबीर holding the cursed ticket.",
        thumbnail_text_items=[
            "Top-left banner: हॉरर सीरीज़",
            "Main title in distressed white: आख़िरी बस",
            "Large blood-red lettering: टिकट नंबर ०",
            "Bottom banner: पूरी कहानी",
        ],
        thumbnail_visual="terrified कबीर holding the cursed ticket",
    )

    gen = GeminiImageGenerator(
        api_key="test-key",
        model="gemini-3.1-flash-image-preview",
        image_size="2K",
    )
    out_thumb = tmp_path / "thumbnail.png"
    gen.generate_thumbnail(
        "आख़िरी बस — टिकट नंबर ०",
        out_thumb,
        thumbnail_spec=spec,
        reference_template_path=template_path,
        story_scene_images=[ref1],
        target_dimensions=(1920, 1080),
    )

    image_parts = [p for p in captured["contents"] if not isinstance(p, str)]
    # Thumbnail template + Scene 1 reference image
    assert len(image_parts) == 2
    final_prompt = captured["contents"][-1]
    assert "हॉरर सीरीज़" in final_prompt
    assert "आख़िरी बस" in final_prompt
    assert "टिकट नंबर ०" in final_prompt
    assert "पूरी कहानी" in final_prompt
    assert "कबीर" in final_prompt
    with Image.open(out_thumb) as im:
        assert im.size == (1920, 1080)


def test_image_generator_uses_longer_backoff_on_429_rate_limit(tmp_path: Path, monkeypatch):
    sleeps: list[float] = []
    attempts = {"count": 0}
    buf = io.BytesIO()
    Image.new("RGB", (320, 180), color=(0, 0, 0)).save(buf, format="PNG")
    png_bytes = buf.getvalue()

    class Flaky429Models:
        def generate_content(self, *, model, contents, config):
            attempts["count"] += 1
            if attempts["count"] <= 2:
                raise RuntimeError("429 RESOURCE_EXHAUSTED. Resource exhausted.")
            part = SimpleNamespace(inline_data=SimpleNamespace(data=png_bytes, mime_type="image/png"))
            return SimpleNamespace(candidates=[SimpleNamespace(content=SimpleNamespace(parts=[part]))])

    monkeypatch.setattr("story_narrator.images.time.sleep", lambda s: sleeps.append(s))

    gen = GeminiImageGenerator(
        client=SimpleNamespace(models=Flaky429Models()),
        model="gemini-3.1-flash-image",
        max_retries=5,
        retry_backoff_seconds=2.0,
        rate_limit_backoff_seconds=15.0,
    )
    out = tmp_path / "scene_03.png"
    gen.generate_scene_image(
        "Foggy bus",
        out,
        story_name="Test",
        scene_number=3,
        target_dimensions=(1920, 1080),
    )

    assert out.is_file()
    assert attempts["count"] == 3
    assert sleeps == [15.0, 30.0]
