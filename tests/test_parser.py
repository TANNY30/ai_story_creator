"""Unit tests for the Hindi story script parser."""

from pathlib import Path

import pytest

from story_narrator.parser import StoryParseError, parse_story_script, parse_timestamp


def test_parse_timestamp_mm_ss_and_hh_mm_ss():
    assert parse_timestamp("00:00") == 0.0
    assert parse_timestamp("01:30") == 90.0
    assert parse_timestamp("01:02:05") == 3725.0


def test_parse_exact_user_format_with_relative_timelines():
    script = '''“””
Story Name : रहस्यमयी हवेली
नीचे वॉइसओवर के लिए देवनागरी विराम-चिह्नों, संवादों, पूर्ण विराम और नाटकीय ठहरावों के साथ स्क्रिप्ट दी गई है। Visual और SFX निर्देश केवल एडिटिंग के लिए हैं; उन्हें वॉइसओवर में न पढ़ें।
Scene 1 - अँधेरी रात
00:00–01:30 [image to be displayed for this period]
Narration:
घड़ी में बारह बज चुके थे...
बाहर तेज़ हवा चल रही थी।

Visual — Image : A haunted Indian haveli in heavy rain at midnight, lightning in background.
SFX: Thunder rumble and howling wind.
—————

Scene 2- बंद दरवाज़ा
00:00–01:30 [image to be displayed for this period]
Narration:
दरवाज़े पर किसी ने तीन बार दस्तक दी...
"कौन है?" मैंने काँपती आवाज़ में पूछा।

Visual — Image : Close-up of a heavy carved wooden door rattling in dim lantern light.
SFX: Three slow wooden knocks, eerie creaking hinges.
—————

Ending narration
उस रात के बाद वह दरवाज़ा फिर कभी नहीं खुला...
और आज भी वहाँ से वही दस्तक सुनाई देती है।
“””'''

    parsed = parse_story_script(script)

    assert parsed.story_name == "रहस्यमयी हवेली"
    assert "Visual और SFX निर्देश" in parsed.preamble
    assert len(parsed.scenes) == 2

    s1, s2 = parsed.scenes
    assert s1.number == 1
    assert s1.title == "अँधेरी रात"
    assert s1.start_sec == 0.0
    assert s1.end_sec == 90.0
    assert "घड़ी में बारह बज चुके थे..." in s1.narration
    assert "Visual" not in s1.narration
    assert "SFX" not in s1.narration
    assert "वॉइसओवर में न पढ़ें" not in s1.narration
    assert "haunted Indian haveli" in s1.visual_prompt
    assert "Thunder rumble" in s1.sfx

    # Scene 2 repeated 00:00–01:30 -> resolved sequentially to 90..180
    assert s2.number == 2
    assert s2.title == "बंद दरवाज़ा"
    assert s2.start_sec == 90.0
    assert s2.end_sec == 180.0
    assert "दस्तक दी" in s2.narration
    assert "wooden door" in s2.visual_prompt
    assert "Three slow wooden knocks" in s2.sfx

    assert parsed.ending is not None
    assert "वह दरवाज़ा फिर कभी नहीं खुला" in parsed.ending.narration


def test_parse_sample_story_file():
    """Verify parsing of the user's revised 8-scene sample_story.txt format."""
    sample_path = Path(__file__).resolve().parent.parent / "sample_story.txt"
    parsed = parse_story_script(sample_path.read_text(encoding="utf-8"))

    assert parsed.story_name == "आख़िरी बस — टिकट नंबर ०"
    assert len(parsed.scenes) == 8

    # Check timestamps across all 8 scenes
    expected_spans = [
        (0.0, 90.0),
        (90.0, 170.0),
        (170.0, 250.0),
        (250.0, 330.0),
        (330.0, 420.0),
        (420.0, 510.0),
        (510.0, 600.0),
        (600.0, 705.0),
    ]
    for scene, (exp_start, exp_end) in zip(parsed.scenes, expected_spans, strict=True):
        assert scene.start_sec == exp_start
        assert scene.end_sec == exp_end
        assert scene.narration.strip()
        assert scene.visual_prompt.strip()
        assert scene.sfx.strip()
        assert "Visual — Image" not in scene.narration
        assert "SFX:" not in scene.narration
        assert "Opening hook" not in scene.narration

    assert parsed.ending is not None
    assert "अगर आधी रात को किसी सुनसान रास्ते" in parsed.ending.narration
    assert "शुभ रात्रि!" in parsed.ending.narration
    # Ensure Scene images and thumbnail instructions NEVER leak into Ending narration
    assert "Scene images and thumbnail" not in parsed.ending.narration
    assert "Thumbnail text" not in parsed.ending.narration
    assert "Subscribe CTA" not in parsed.ending.narration

    assert parsed.thumbnail is not None
    assert len(parsed.thumbnail.thumbnail_text_items) == 4
    assert "Top-left banner: हॉरर सीरीज़" in parsed.thumbnail.thumbnail_text_items
    assert "Main title in distressed white: आख़िरी बस" in parsed.thumbnail.thumbnail_text_items
    assert "Large blood-red lettering: टिकट नंबर ०" in parsed.thumbnail.thumbnail_text_items
    assert "Bottom banner: पूरी कहानी" in parsed.thumbnail.thumbnail_text_items
    assert "कबीर" in parsed.thumbnail.thumbnail_visual
    assert "दीनानाथ" in parsed.thumbnail.thumbnail_visual
    assert "vintage bus" in parsed.thumbnail.scene_guidance


def test_parse_empty_or_invalid_script_raises():
    with pytest.raises(StoryParseError):
        parse_story_script("   \n\t  ")

    with pytest.raises(StoryParseError):
        parse_story_script("Story Name : No Scenes Here\nJust random text.")
