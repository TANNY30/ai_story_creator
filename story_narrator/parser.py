"""Parser for Hindi horror story scripts with scene timelines, narration, visuals, SFX, and thumbnails."""

from __future__ import annotations

import re
from typing import Literal

from story_narrator.models import EndingSection, Scene, StoryScript, ThumbnailSpec


class StoryParseError(ValueError):
    """Raised when a story script cannot be parsed into valid scenes."""


# Header and field patterns
_STORY_NAME_RE = re.compile(
    r"^\s*(?:#{1,6}\s*)?(?:\*{1,2})?(?:Story\s*Name|Title|कहानी\s*का\s*नाम)\s*[:\-–—]\s*(.+?)\s*(?:\*{1,2})?\s*$",
    re.IGNORECASE,
)

_EDITORIAL_PREAMBLE_HINTS = (
    "वॉइसओवर में न पढ़ें",
    "केवल एडिटिंग के लिए",
    "visual और sfx",
    "do not read",
)

_SCENE_HEADER_RE = re.compile(
    r"^\s*(?:(?:#{1,6}|\d+\.)\s*)?(?:\*{1,2})?Scene\s*(\d+)\s*(?:[:\-–—]\s*(.*?))?\s*(?:\*{1,2})?\s*$",
    re.IGNORECASE,
)

_TIMESTAMP_RANGE_RE = re.compile(
    r"(?P<start>\d{1,2}:\d{2}(?::\d{2})?)\s*(?:[-–—]+|to)\s*(?P<end>\d{1,2}:\d{2}(?::\d{2})?)",
    re.IGNORECASE,
)

_INLINE_NARRATION_MARKER_RE = re.compile(
    r"(?:Narration|Voiceover|वॉइसओवर)(?:\s*\([^)]*\))?\s*:\s*(.*)$",
    re.IGNORECASE,
)

_NARRATION_HEADER_RE = re.compile(
    r"^\s*(?:\*{1,2})?(?:Narration|Voiceover|वॉइसओवर)(?:\s*\([^)]*\))?\s*:?\s*(?:\*{1,2})?\s*(.*)$",
    re.IGNORECASE,
)

_VISUAL_HEADER_RE = re.compile(
    r"^\s*(?:\*{1,2})?(?:Visual\s*(?:[-–—:]\s*Image(?:\s*\d+)?)?|Image(?:\s*\d+)?(?:\s*(?:Prompt|Instruction|Description))?)\s*[:\-–—]\s*(?:\*{1,2})?\s*(.*)$",
    re.IGNORECASE,
)

_SFX_HEADER_RE = re.compile(
    r"^\s*(?:\*{1,2})?(?:SFX|Sound\s*Effects?)\s*[:\-–—]\s*(?:\*{1,2})?\s*(.*)$",
    re.IGNORECASE,
)

_ENDING_HEADER_RE = re.compile(
    r"^\s*(?:(?:#{1,6}|\d+\.)\s*)?(?:\*{1,2})?(?:Ending\s+narration|Outro(?:\s+narration)?|अंतिम\s+(?:कथन|वॉइसओवर))\s*(?:(?P<sep>[:\-–—])\s*(?P<rest>.*?))?\s*(?:\*{1,2})?\s*$",
    re.IGNORECASE,
)

_THUMBNAIL_SECTION_RE = re.compile(
    r"^\s*(?:(?:#{1,6}|\d+\.)\s*)?(?:\*{1,2})?(?:Scene\s+images?\s+and\s+thumbnail|Thumbnail(?:\s+(?:instructions?|requirements?|spec|specification|prompt|section))?)\b.*$",
    re.IGNORECASE,
)

_THUMBNAIL_TEXT_HEADER_RE = re.compile(
    r"^\s*(?:\*{1,2})?Thumbnail\s+text\s*:?\s*(?:\*{1,2})?\s*$",
    re.IGNORECASE,
)

_BULLET_LINE_RE = re.compile(r"^\s*[-*•]\s*(.+?)\s*$")

_SEPARATOR_RE = re.compile(r"^\s*[-–—_=*·•~]{3,}\s*$")


def parse_timestamp(ts: str) -> float:
    """Parse MM:SS or HH:MM:SS into seconds."""
    parts = [int(p) for p in ts.strip().split(":")]
    if len(parts) == 2:
        minutes, seconds = parts
        return float(minutes * 60 + seconds)
    if len(parts) == 3:
        hours, minutes, seconds = parts
        return float(hours * 3600 + minutes * 60 + seconds)
    raise StoryParseError(f"Invalid timestamp format: '{ts}'")


def _strip_outer_quotes(text: str) -> str:
    """Remove wrapping triple quotes (ASCII or curly) if pasted directly from a template."""
    cleaned = text.strip()
    for quote in ('"""', "'''", "“””", "“““", "”””"):
        if cleaned.startswith(quote):
            cleaned = cleaned[len(quote) :].strip()
        if cleaned.endswith(quote):
            cleaned = cleaned[: -len(quote)].strip()
    return cleaned


def _clean_block(lines: list[str]) -> str:
    """Join lines into clean text while preserving paragraph breaks and Devanagari punctuation."""
    stripped = [line.rstrip() for line in lines]
    while stripped and not stripped[0].strip():
        stripped.pop(0)
    while stripped and not stripped[-1].strip():
        stripped.pop()
    out: list[str] = []
    blank_run = 0
    for line in stripped:
        if not line.strip():
            blank_run += 1
            if blank_run <= 1:
                out.append("")
        else:
            blank_run = 0
            out.append(line.strip())
    return "\n".join(out)


def _is_editorial_preamble(line: str) -> bool:
    lower = line.lower()
    return any(hint in lower for hint in _EDITORIAL_PREAMBLE_HINTS)


def _parse_thumbnail_spec(lines: list[str]) -> ThumbnailSpec | None:
    """Extract structured scene guidance, thumbnail text bullets, and visual prompt."""
    raw = _clean_block(lines)
    if not raw:
        return None

    in_text_bullets = False
    text_items: list[str] = []
    scene_guidance_lines: list[str] = []
    visual_lines: list[str] = []

    for line in raw.split("\n"):
        stripped = line.strip()
        if not stripped:
            continue

        if _THUMBNAIL_TEXT_HEADER_RE.match(stripped):
            in_text_bullets = True
            continue

        m_bullet = _BULLET_LINE_RE.match(stripped)
        if m_bullet and (in_text_bullets or ":" in m_bullet.group(1)):
            text_items.append(m_bullet.group(1).strip())
            in_text_bullets = True
            continue

        # Any non-bullet line after bullet list ends the bullet block
        if in_text_bullets:
            in_text_bullets = False
            visual_lines.append(stripped)
            continue

        lower = stripped.lower()
        if "scene image" in lower and "thumbnail" not in lower:
            scene_guidance_lines.append(stripped)
        elif "thumbnail" in lower:
            visual_lines.append(stripped)
            if "scene image" in lower:
                scene_guidance_lines.append(stripped)
        else:
            scene_guidance_lines.append(stripped)

    return ThumbnailSpec(
        raw_instructions=raw,
        scene_guidance="\n".join(scene_guidance_lines).strip(),
        thumbnail_text_items=text_items,
        thumbnail_visual="\n".join(visual_lines).strip(),
    )


def _resolve_timelines(scenes: list[Scene]) -> None:
    """Resolve raw scene timestamps into continuous absolute start/end seconds.

    Handles both cumulative timelines (00:00–01:30, 01:30–03:00) and relative per-scene
    durations (00:00–01:30, 00:00–01:30) where each scene's timestamp starts at 00:00
    or earlier than the previous scene's end.
    """
    prev_end = 0.0
    for idx, scene in enumerate(scenes):
        if scene.raw_start_sec is None or scene.raw_end_sec is None:
            scene.start_sec = None
            scene.end_sec = None
            continue

        raw_duration = scene.raw_end_sec - scene.raw_start_sec
        if raw_duration <= 0:
            raise StoryParseError(
                f"Scene {scene.number} has non-positive timeline duration: '{scene.raw_timeline}'"
            )

        if idx > 0 and scene.raw_start_sec < prev_end:
            scene.start_sec = prev_end
            scene.end_sec = prev_end + raw_duration
        else:
            scene.start_sec = scene.raw_start_sec
            scene.end_sec = scene.raw_end_sec

        prev_end = scene.end_sec


def parse_story_script(raw_text: str) -> StoryScript:
    """Parse a Hindi story script into structured scenes, narration, visuals, SFX, and thumbnail specs.

    Ensures preamble instructions, Visual prompts, SFX cues, and thumbnail instructions are
    strictly separated from voiceover narration text.
    """
    if not raw_text or not raw_text.strip():
        raise StoryParseError("Story script is empty.")

    text = _strip_outer_quotes(raw_text.replace("\r\n", "\n").replace("\r", "\n"))
    lines = text.split("\n")

    story_name: str | None = None
    preamble_lines: list[str] = []
    scenes: list[Scene] = []
    ending_narration_lines: list[str] = []
    ending_visual_lines: list[str] = []
    ending_sfx_lines: list[str] = []
    thumbnail_lines: list[str] = []
    has_ending = False
    in_thumbnail_section = False

    current_scene: dict | None = None
    section: Literal[
        "preamble",
        "scene_meta",
        "narration",
        "visual",
        "sfx",
        "ending_narration",
        "ending_visual",
        "ending_sfx",
        "thumbnail",
    ] = "preamble"

    def finalize_scene() -> None:
        nonlocal current_scene
        if current_scene is None:
            return
        scenes.append(
            Scene(
                number=current_scene["number"],
                title=current_scene["title"],
                raw_timeline=current_scene["raw_timeline"],
                raw_start_sec=current_scene["raw_start_sec"],
                raw_end_sec=current_scene["raw_end_sec"],
                narration=_clean_block(current_scene["narration"]),
                visual_prompt=_clean_block(current_scene["visual"]),
                sfx=_clean_block(current_scene["sfx"]),
            )
        )
        current_scene = None

    for line in lines:
        stripped = line.strip()

        # Once inside the trailing "Scene images and thumbnail" section, capture everything there
        if in_thumbnail_section:
            if not _SEPARATOR_RE.match(stripped):
                thumbnail_lines.append(line)
            continue

        # Detect start of "Scene images and thumbnail" section (only after at least one scene)
        if (scenes or current_scene is not None) and _THUMBNAIL_SECTION_RE.match(line):
            finalize_scene()
            in_thumbnail_section = True
            section = "thumbnail"
            continue

        # Separator lines (—————) mark visual breaks between scenes
        if _SEPARATOR_RE.match(stripped):
            if section in ("visual", "sfx"):
                section = "scene_meta"
            continue

        # Ending narration section header (e.g. "Ending narration" or "4. Ending narration — Subscribe CTA")
        m_ending = _ENDING_HEADER_RE.match(line)
        if m_ending:
            finalize_scene()
            has_ending = True
            section = "ending_narration"
            sep = m_ending.group("sep")
            rest = (m_ending.group("rest") or "").strip()
            # Only treat trailing text as inline narration if separated by ':' (not a subtitle after '—')
            if sep == ":" and rest:
                ending_narration_lines.append(rest)
            continue

        # New Scene header (e.g. "Scene 1 — सुनसान बस स्टॉप" or "Scene 2- xxx")
        m_scene = _SCENE_HEADER_RE.match(line)
        if m_scene:
            finalize_scene()
            scene_num = int(m_scene.group(1))
            scene_title = (m_scene.group(2) or "").strip()

            raw_timeline = ""
            raw_start = None
            raw_end = None
            m_inline_ts = _TIMESTAMP_RANGE_RE.search(scene_title)
            if m_inline_ts:
                raw_timeline = m_inline_ts.group(0)
                raw_start = parse_timestamp(m_inline_ts.group("start"))
                raw_end = parse_timestamp(m_inline_ts.group("end"))
                scene_title = _TIMESTAMP_RANGE_RE.sub("", scene_title).strip(" ()[]-–—")

            current_scene = {
                "number": scene_num,
                "title": scene_title,
                "raw_timeline": raw_timeline,
                "raw_start_sec": raw_start,
                "raw_end_sec": raw_end,
                "narration": [],
                "visual": [],
                "sfx": [],
            }
            section = "scene_meta"
            continue

        # Story Name / Preamble lines before Scene 1
        if current_scene is None and not has_ending:
            if not stripped:
                continue
            if story_name is None:
                m_name = _STORY_NAME_RE.match(line)
                if m_name:
                    story_name = m_name.group(1).strip().strip('"').strip("'").strip("“”")
                    continue
                if not _is_editorial_preamble(stripped):
                    # First non-empty line is the story name directly (revised format)
                    story_name = stripped.strip("#* ").strip('"').strip("'").strip("“”")
                    continue
            preamble_lines.append(stripped)
            continue

        # Handle Ending section contents
        if has_ending:
            m_vis = _VISUAL_HEADER_RE.match(line)
            if m_vis:
                section = "ending_visual"
                if m_vis.group(1).strip():
                    ending_visual_lines.append(m_vis.group(1).strip())
                continue

            m_sfx = _SFX_HEADER_RE.match(line)
            if m_sfx:
                section = "ending_sfx"
                if m_sfx.group(1).strip():
                    ending_sfx_lines.append(m_sfx.group(1).strip())
                continue

            if section == "ending_visual":
                ending_visual_lines.append(line)
            elif section == "ending_sfx":
                ending_sfx_lines.append(line)
            else:
                m_nar = _NARRATION_HEADER_RE.match(line)
                if m_nar and stripped.lower().startswith(("narration", "voiceover", "वॉइसओवर")):
                    if m_nar.group(1).strip():
                        ending_narration_lines.append(m_nar.group(1).strip())
                else:
                    ending_narration_lines.append(line)
            continue

        # Inside a Scene: check Visual / SFX / Narration headers and timestamp line
        m_vis = _VISUAL_HEADER_RE.match(line)
        if m_vis:
            section = "visual"
            if m_vis.group(1).strip():
                current_scene["visual"].append(m_vis.group(1).strip())
            continue

        m_sfx = _SFX_HEADER_RE.match(line)
        if m_sfx:
            section = "sfx"
            if m_sfx.group(1).strip():
                current_scene["sfx"].append(m_sfx.group(1).strip())
            continue

        if section == "scene_meta":
            # Check for timestamp line first (handles "00:00–01:30 | Opening hookNarration:" too!)
            if current_scene["raw_start_sec"] is None:
                m_ts = _TIMESTAMP_RANGE_RE.search(stripped)
                if m_ts:
                    current_scene["raw_timeline"] = stripped
                    current_scene["raw_start_sec"] = parse_timestamp(m_ts.group("start"))
                    current_scene["raw_end_sec"] = parse_timestamp(m_ts.group("end"))
                    # Check if "Narration:" is glued onto the same timestamp line
                    m_inline_nar = _INLINE_NARRATION_MARKER_RE.search(stripped)
                    if m_inline_nar:
                        section = "narration"
                        trailing = m_inline_nar.group(1).strip()
                        if trailing:
                            current_scene["narration"].append(trailing)
                    continue

            # Check for standalone Narration header
            m_nar = _NARRATION_HEADER_RE.match(line)
            if m_nar:
                section = "narration"
                if m_nar.group(1).strip():
                    current_scene["narration"].append(m_nar.group(1).strip())
                continue

            # Non-empty line in scene_meta after timeline without explicit "Narration:" label
            if stripped:
                section = "narration"
                current_scene["narration"].append(line)
            continue

        if section == "narration":
            current_scene["narration"].append(line)
        elif section == "visual":
            current_scene["visual"].append(line)
        elif section == "sfx":
            current_scene["sfx"].append(line)

    finalize_scene()

    if not scenes:
        raise StoryParseError(
            "No scenes found in script. Expected headers like 'Scene 1 — ...'."
        )

    _resolve_timelines(scenes)

    ending_section: EndingSection | None = None
    if has_ending:
        ending_narration = _clean_block(ending_narration_lines)
        ending_visual = _clean_block(ending_visual_lines)
        ending_sfx = _clean_block(ending_sfx_lines)
        if ending_narration or ending_visual or ending_sfx:
            ending_section = EndingSection(
                narration=ending_narration,
                visual_prompt=ending_visual,
                sfx=ending_sfx,
            )

    thumbnail_spec = _parse_thumbnail_spec(thumbnail_lines) if in_thumbnail_section else None

    return StoryScript(
        story_name=story_name or "Untitled_Story",
        preamble="\n".join(preamble_lines).strip(),
        scenes=scenes,
        ending=ending_section,
        thumbnail=thumbnail_spec,
    )
