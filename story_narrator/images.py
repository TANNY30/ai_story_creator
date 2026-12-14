"""16:9 1080p/2K scene image generation with cross-scene visual continuity."""

from __future__ import annotations

import base64
import io
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from google import genai
from google.genai import types
from PIL import Image, ImageOps

from story_narrator.models import ThumbnailSpec
from story_narrator.usage import RawCallUsage, estimate_image_usage, extract_usage_metadata

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ReferenceSceneImage:
    """A previously generated scene frame used as visual continuity context."""

    scene_number: int
    scene_title: str
    visual_prompt: str
    image_path: Path


class ImageBackend(Protocol):
    """Protocol implemented by GeminiImageGenerator (and test fakes)."""

    def generate_scene_image(
        self,
        visual_prompt: str,
        output_path: Path,
        *,
        story_name: str,
        scene_number: int,
        scene_title: str = "",
        target_dimensions: tuple[int, int] = (1920, 1080),
        previous_images: list[ReferenceSceneImage] | None = None,
        story_visual_guidance: str = "",
    ) -> Path:
        """Generate a 16:9 image at target_dimensions and save as PNG."""
        ...

    def generate_end_screen(
        self,
        story_name: str,
        output_path: Path,
        *,
        reference_template_path: Path | None = None,
        story_scene_images: list[ReferenceSceneImage] | None = None,
        target_dimensions: tuple[int, int] = (1920, 1080),
    ) -> Path:
        """Generate the 16:9 branded horror end screen with story_name on the left window."""
        ...

    def generate_thumbnail(
        self,
        story_name: str,
        output_path: Path,
        *,
        thumbnail_spec: ThumbnailSpec | None = None,
        reference_template_path: Path | None = None,
        story_scene_images: list[ReferenceSceneImage] | None = None,
        target_dimensions: tuple[int, int] = (1920, 1080),
    ) -> Path:
        """Generate the 16:9 branded YouTube horror thumbnail."""
        ...


def select_reference_images(
    history: list[ReferenceSceneImage],
    window: int,
) -> list[ReferenceSceneImage]:
    """Select previous scene images to pass as visual continuity context.

    When history exceeds `window` (and window >= 2), retains the establishing first scene
    plus the most recent `window - 1` scene(s) in chronological order so both overall
    character/world identity and immediate scene-to-scene continuity stay consistent.
    """
    if window <= 0 or not history:
        return []
    if len(history) <= window:
        return list(history)
    if window == 1:
        return [history[-1]]
    return [history[0], *history[-(window - 1) :]]


def build_image_prompt(
    visual_prompt: str,
    *,
    story_name: str,
    scene_number: int,
    scene_title: str = "",
    has_reference_images: bool = False,
    story_visual_guidance: str = "",
) -> str:
    """Enrich a scene's visual instruction with 16:9 cinematic horror framing & continuity rules."""
    core = visual_prompt.strip()
    title_part = f" - {scene_title}" if scene_title else ""
    if not core:
        core = (
            f"Eerie midnight horror scene for the Indian suspense story '{story_name}' "
            f"(Scene {scene_number}{title_part}), dimly lit, misty shadows, haunting atmosphere."
        )

    guidance_block = ""
    if story_visual_guidance.strip():
        guidance_block = f"\n\nStory-wide visual direction:\n{story_visual_guidance.strip()}"

    continuity_block = ""
    if has_reference_images:
        continuity_block = (
            "\n\nVisual continuity rules (CRITICAL):\n"
            "- Maintain strict visual consistency with the previous scene reference image(s) provided above: "
            "keep the same character appearance (face, hair, build, clothing), recurring locations/architecture, "
            "color grading, lighting palette, fog/atmosphere, and cinematic film look.\n"
            "- Depict the NEW moment, action, and camera framing described in the current scene instruction below — "
            "do NOT simply copy or duplicate an earlier frame."
        )

    return (
        f"Current Scene to Generate — Scene {scene_number}{title_part} (Story: '{story_name}'):\n"
        f"{core}"
        f"{guidance_block}"
        f"{continuity_block}\n\n"
        "Art direction: Cinematic 16:9 widescreen film still, atmospheric Indian horror aesthetic, "
        "moody low-key chiaroscuro lighting, rich shadows, razor-sharp 2K detail, photorealistic "
        "textures. Do not render any text, titles, captions, subtitles, or watermarks."
    )


def _encode_reference_image_jpeg(image_path: Path, max_width: int = 1024) -> bytes:
    """Load a previously generated scene image and downscale gently for fast multimodal reference."""
    with Image.open(image_path) as img:
        rgb = img.convert("RGB")
        if rgb.width > max_width:
            ratio = max_width / float(rgb.width)
            new_size = (max_width, max(1, int(round(rgb.height * ratio))))
            rgb = rgb.resize(new_size, Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=90, optimize=True)
        return buf.getvalue()


def build_gemini_image_contents(
    visual_prompt: str,
    *,
    story_name: str,
    scene_number: int,
    scene_title: str = "",
    previous_images: list[ReferenceSceneImage] | None = None,
    story_visual_guidance: str = "",
) -> list[str | types.Part]:
    """Build multimodal `contents` combining previous scene reference images + current scene prompt."""
    valid_refs = [ref for ref in (previous_images or []) if ref.image_path.is_file()]
    main_prompt = build_image_prompt(
        visual_prompt,
        story_name=story_name,
        scene_number=scene_number,
        scene_title=scene_title,
        has_reference_images=bool(valid_refs),
        story_visual_guidance=story_visual_guidance,
    )

    if not valid_refs:
        return [main_prompt]

    contents: list[str | types.Part] = [
        (
            f"Below are previously generated reference frames from earlier scenes of '{story_name}'. "
            "Use them to maintain consistent characters, outfits, locations, lighting, and visual tone."
        )
    ]

    for ref in valid_refs:
        title_suffix = f" ({ref.scene_title})" if ref.scene_title else ""
        prompt_summary = f" — Script visual: {ref.visual_prompt.strip()}" if ref.visual_prompt.strip() else ""
        contents.append(f"Reference image from Scene {ref.scene_number}{title_suffix}{prompt_summary}:")
        ref_bytes = _encode_reference_image_jpeg(ref.image_path)
        contents.append(types.Part.from_bytes(data=ref_bytes, mime_type="image/jpeg"))

    contents.append(main_prompt)
    return contents


def build_end_screen_prompt(
    story_name: str,
    *,
    has_template: bool = True,
    has_story_scenes: bool = False,
) -> str:
    """Build detailed instructions for the branded horror end screen matching the reference layout."""
    template_ref = (
        "Recreate the EXACT 16:9 YouTube end-screen structure, layout, proportions, and UI overlays "
        "from the END SCREEN LAYOUT TEMPLATE image provided above."
        "If story scene images are of day time, ignore the template's night-time lighting, moon and instead create a cohesive moody midnight-horror montage "
        if has_template
        else "Create a cinematic 16:9 YouTube horror end-screen frame."
    )
    bg_source = (
        "Replace ONLY the background artwork behind the UI overlays with a cohesive, moody midnight-horror "
        f"montage inspired by the provided scene images of '{story_name}' (preserving their characters, "
        "setting, and eerie mood), rendered with the same dark moonlit teal-blue mist and crimson accent lighting."
        if has_story_scenes
        else f"Create a moody midnight Indian horror background matching the story '{story_name}' with "
        "dark moonlit teal-blue mist and dramatic crimson lighting."
    )

    return (
        f"{template_ref}\n\n"
        "MANDATORY FIXED ELEMENTS (keep identical in style, position, and structure for every story):\n"
        "1. TOP CENTER BANNER: Keep the exact bold white Hindi title 'हॉरर सीरीज़' over the glowing "
        "blood-red horizontal brush splatter with thick crimson blood dripping down from the banner.\n"
        "2. LOWER CENTER CIRCULAR CTA: Keep the exact glowing neon red circle containing the white "
        "thumbs-up icon at top, white 'LIKE &', bold white 'SUBSCRIBE' over a crimson brush stroke bar, "
        "and '— FOR MORE — STORIES' below in white. Directly underneath the circle, keep the exact red "
        "splatter bar with the white YouTube play icon, vertical divider '|', and white notification bell icon.\n"
        "3. LEFT BLOODIED WINDOW (STORY NAME): Keep the exact bottom-left rounded rectangular dark "
        "translucent window with glowing neon red border, cracked glass/cobweb corner texture, and thick "
        "crimson blood dripping down from the top border and bottom edge. Inside this left window, REPLACE "
        f"any previous title with the EXACT current story name: '{story_name}' in bold, highly legible "
        "distressed horror lettering with dramatic glowing highlights and dripping blood-red accents.\n"
        "4. RIGHT BLOODIED WINDOW (EMPTY SLOT): Keep the exact matching bottom-right rounded rectangular "
        "dark translucent window with glowing neon red border, cracked glass/cobweb in the lower-right corner, "
        "and thick crimson blood dripping down from the top border and bottom edge. Keep the interior dark "
        "and completely EMPTY (no text or objects inside — reserved for YouTube's end-screen video card).\n\n"
        f"STORY-SPECIFIC BACKGROUND:\n{bg_source}\n"
        "Do NOT keep any old story title (such as 'लाल डाकघर का आखिरी पत्र'), post office stamp, or envelopes "
        "from the layout template — only keep the UI frames, bloodied dripping windows, 'हॉरर सीरीज़' banner, "
        "and 'LIKE & SUBSCRIBE' badge."
    )


def build_end_screen_contents(
    story_name: str,
    *,
    reference_template_path: Path | None = None,
    story_scene_images: list[ReferenceSceneImage] | None = None,
) -> list[str | types.Part]:
    """Build multimodal `contents` with end-screen template + current story scene frames."""
    has_template = bool(reference_template_path and reference_template_path.is_file())
    valid_scenes = [ref for ref in (story_scene_images or []) if ref.image_path.is_file()]

    contents: list[str | types.Part] = []

    if has_template and reference_template_path is not None:
        contents.append(
            "END SCREEN LAYOUT TEMPLATE — preserve the exact UI structure, 'हॉरर सीरीज़' top banner, "
            "center 'LIKE & SUBSCRIBE' circular badge + YouTube/bell bar, and left & right bloodied dripping windows:"
        )
        contents.append(
            types.Part.from_bytes(
                data=_encode_reference_image_jpeg(reference_template_path),
                mime_type="image/jpeg",
            )
        )

    if valid_scenes:
        contents.append(
            f"CURRENT STORY SCENE REFERENCES for '{story_name}' — use these visuals for the eerie "
            "background artwork behind the end-screen overlays:"
        )
        for ref in valid_scenes:
            title_suffix = f" ({ref.scene_title})" if ref.scene_title else ""
            contents.append(f"Story Scene {ref.scene_number}{title_suffix}:")
            contents.append(
                types.Part.from_bytes(
                    data=_encode_reference_image_jpeg(ref.image_path),
                    mime_type="image/jpeg",
                )
            )

    contents.append(
        build_end_screen_prompt(
            story_name,
            has_template=has_template,
            has_story_scenes=bool(valid_scenes),
        )
    )
    return contents


def build_thumbnail_prompt(
    story_name: str,
    *,
    thumbnail_spec: ThumbnailSpec | None = None,
    has_template: bool = True,
    has_story_scenes: bool = False,
) -> str:
    """Build detailed instructions for the 16:9 YouTube horror thumbnail matching the template."""
    template_ref = (
        "Recreate the 16:9 YouTube horror thumbnail layout, visual hierarchy, typography style but change background as per scenes from the story. "
        "blood drips, cracked glass framing, and high-contrast moonlit blue + blood-red lighting if scenes/scene images are night-time else replace moon and window with something cohesive with the story's scene images and sinister atmosphere."
        "the THUMBNAIL LAYOUT TEMPLATE image has been provided above. But, exactly follow that if scenes are of night-time, else go with sun or day time lighting and a cohesive sinister atmosphere."
        if has_template
        else "Create a dramatic, high-CTR 16:9 Indian horror YouTube thumbnail."
    )

    if thumbnail_spec and thumbnail_spec.thumbnail_text_items:
        text_lines = "\n".join(f"- {item}" for item in thumbnail_spec.thumbnail_text_items)
    else:
        # Clean fallback splitting "Title — Subtitle" into distressed white + blood-red lines
        parts = [p.strip() for p in story_name.replace("–", "—").split("—", maxsplit=1) if p.strip()]
        white_title = parts[0] if parts else story_name
        red_title = parts[1] if len(parts) > 1 else ""
        default_items = [
            "Top-left banner: हॉरर सीरीज़",
            f"Main title in distressed white: {white_title}",
        ]
        if red_title:
            default_items.append(f"Large blood-red lettering: {red_title}")
        default_items.append("Bottom banner: पूरी कहानी")
        text_lines = "\n".join(f"- {item}" for item in default_items)

    visual_block = ""
    if thumbnail_spec and thumbnail_spec.raw_instructions.strip():
        visual_block = (
            "\n\nSTORY-SPECIFIC THUMBNAIL REQUIREMENTS FROM SCRIPT:\n"
            f"{thumbnail_spec.raw_instructions.strip()}"
        )

    scene_ref_note = (
        "\nUse the CURRENT STORY SCENE REFERENCES provided above to keep the protagonist, villain/ghost, "
        "key cursed object, and haunted location/vehicle visually identical to the story's video scenes."
        if has_story_scenes
        else ""
    )

    return (
        f"{template_ref}\n\n"
        "MANDATORY STRUCTURE & TYPOGRAPHY (follow the template's exact placement & style):\n"
        f"{text_lines}\n\n"
        "LAYOUT RULES:\n"
        "1. TOP-LEFT BANNER: Angled crimson blood-splatter ribbon with bold white Hindi text as specified above.\n"
        "2. LEFT / CENTER-LEFT MASSIVE HORROR TITLE: Stacked large Devanagari typography — distressed white upper "
        "text with dripping blood edges and huge jagged glowing blood-red lower lettering with thick crimson drips.\n"
        "3. BOTTOM-LEFT BANNER: Torn weathered parchment/gold scroll banner with bold dark Hindi text and red underline.\n"
        "4. RIGHT & FOREGROUND HORROR MONTAGE: Terrified protagonist in dramatic foreground holding the story's "
        "cursed item, sinister villain/ghost looming behind a cracked/cobwebbed red-lit window frame on the right, "
        "and a full moon over misty dark hills and the story's haunted landmark/vehicle in the upper background.\n"
        f"{scene_ref_note}"
        f"{visual_block}\n\n"
        "CRITICAL: Render every Devanagari word clearly and accurately with NO typos. Do NOT keep any old title "
        "('लाल डाकघर का आखिरी पत्र'), post office building, or old characters from the layout template — "
        "replace all story visuals and title text with the current story while keeping the exact thumbnail structure."
    )


def build_thumbnail_contents(
    story_name: str,
    *,
    thumbnail_spec: ThumbnailSpec | None = None,
    reference_template_path: Path | None = None,
    story_scene_images: list[ReferenceSceneImage] | None = None,
) -> list[str | types.Part]:
    """Build multimodal `contents` with thumbnail template + current story scene images."""
    has_template = bool(reference_template_path and reference_template_path.is_file())
    valid_scenes = [ref for ref in (story_scene_images or []) if ref.image_path.is_file()]

    contents: list[str | types.Part] = []

    if has_template and reference_template_path is not None:
        contents.append(
            "THUMBNAIL LAYOUT TEMPLATE — match this exact 16:9 YouTube horror thumbnail composition, "
            "top-left red 'हॉरर सीरीज़' banner, massive stacked white + dripping blood-red Hindi title, "
            "bottom-left torn parchment 'पूरी कहानी' banner, cracked red-lit window on the right, and moonlit lighting:"
        )
        contents.append(
            types.Part.from_bytes(
                data=_encode_reference_image_jpeg(reference_template_path),
                mime_type="image/jpeg",
            )
        )

    if valid_scenes:
        contents.append(
            f"CURRENT STORY SCENE REFERENCES for '{story_name}' — match the characters, haunted vehicle/location, "
            "and props from these frames in the thumbnail:"
        )
        for ref in valid_scenes:
            title_suffix = f" ({ref.scene_title})" if ref.scene_title else ""
            contents.append(f"Story Scene {ref.scene_number}{title_suffix}:")
            contents.append(
                types.Part.from_bytes(
                    data=_encode_reference_image_jpeg(ref.image_path),
                    mime_type="image/jpeg",
                )
            )

    contents.append(
        build_thumbnail_prompt(
            story_name,
            thumbnail_spec=thumbnail_spec,
            has_template=has_template,
            has_story_scenes=bool(valid_scenes),
        )
    )
    return contents


def normalize_and_save_16_9_image(
    image_bytes: bytes | str,
    output_path: Path,
    target_dimensions: tuple[int, int],
) -> Path:
    """Decode generated image bytes, fit cleanly to exact 16:9 dimensions, and save as PNG."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    raw = base64.b64decode(image_bytes) if isinstance(image_bytes, str) else bytes(image_bytes)

    with Image.open(io.BytesIO(raw)) as img:
        rgb = img.convert("RGB")
        if rgb.size != target_dimensions:
            rgb = ImageOps.fit(
                rgb,
                target_dimensions,
                method=Image.Resampling.LANCZOS,
                centering=(0.5, 0.5),
            )
        rgb.save(output_path, format="PNG", optimize=True)

    return output_path


def _is_rate_limit_error(exc: Exception) -> bool:
    code = getattr(exc, "code", None)
    if code == 429:
        return True
    msg = str(exc)
    return "429" in msg or "RESOURCE_EXHAUSTED" in msg


class GeminiImageGenerator:
    """Generates 16:9 1080p/2K scene frames with cross-scene visual continuity."""

    def __init__(
        self,
        *,
        model: str,
        api_key: str = "",
        client: genai.Client | None = None,
        image_size: str = "2K",
        max_retries: int = 5,
        retry_backoff_seconds: float = 2.0,
        rate_limit_backoff_seconds: float = 15.0,
    ) -> None:
        if not model or not model.strip():
            raise ValueError("IMAGE_MODEL must be configured in .env.")
        if client is not None:
            self.client = client
        elif api_key:
            self.client = genai.Client(api_key=api_key)
        else:
            raise ValueError(
                "Either a configured genai.Client (Vertex AI service account) or GEMINI_API_KEY is required."
            )
        self.model = model
        self.image_size = image_size
        self.max_retries = max_retries
        self.retry_backoff_seconds = retry_backoff_seconds
        self.rate_limit_backoff_seconds = rate_limit_backoff_seconds
        self.last_usage: RawCallUsage | None = None

    def _compute_retry_delay(self, exc: Exception, attempt: int) -> float:
        if _is_rate_limit_error(exc):
            return min(90.0, self.rate_limit_backoff_seconds * attempt)
        return self.retry_backoff_seconds * (2 ** (attempt - 1))

    def _generate_via_imagen(
        self,
        prompt: str,
        previous_images: list[ReferenceSceneImage] | None = None,
    ) -> bytes:
        # Imagen generate_images is text-only; append previous scene visual descriptions as continuity context
        effective_prompt = prompt
        if previous_images:
            prior_notes = "\n".join(
                f"- Scene {ref.scene_number}: {ref.visual_prompt.strip()}"
                for ref in previous_images
                if ref.visual_prompt.strip()
            )
            if prior_notes:
                effective_prompt = (
                    "Visual continuity context from earlier scenes (keep characters, setting, "
                    f"and color palette consistent):\n{prior_notes}\n\n{prompt}"
                )

        imagen_kwargs: dict = {
            "number_of_images": 1,
            "aspect_ratio": "16:9",
            "output_mime_type": "image/png",
        }
        if self.image_size in ("1K", "2K"):
            imagen_kwargs["image_size"] = self.image_size

        response = self.client.models.generate_images(
            model=self.model,
            prompt=effective_prompt,
            config=types.GenerateImagesConfig(**imagen_kwargs),
        )
        images = getattr(response, "generated_images", None) or []
        if not images or not getattr(images[0], "image", None):
            raise RuntimeError(f"Imagen model ({self.model}) returned no images.")
        img_obj = images[0].image
        image_bytes = getattr(img_obj, "image_bytes", None)
        if image_bytes:
            return image_bytes
        buf = io.BytesIO()
        img_obj.save(buf, format="PNG")
        return buf.getvalue()

    def _generate_via_gemini(self, contents: list[str | types.Part]) -> tuple[bytes, RawCallUsage | None]:
        config = types.GenerateContentConfig(
            response_modalities=["IMAGE"],
            image_config=types.ImageConfig(
                aspect_ratio="16:9",
                image_size=self.image_size,
            ),
        )
        response = self.client.models.generate_content(
            model=self.model,
            contents=contents,
            config=config,
        )
        usage = extract_usage_metadata(response)
        candidates = getattr(response, "candidates", None) or []
        for candidate in candidates:
            content = getattr(candidate, "content", None)
            parts = getattr(content, "parts", None) or []
            for part in parts:
                inline_data = getattr(part, "inline_data", None)
                if inline_data and inline_data.data:
                    return inline_data.data, usage
        raise RuntimeError(f"Gemini image model ({self.model}) returned no image data.")

    def generate_scene_image(
        self,
        visual_prompt: str,
        output_path: Path,
        *,
        story_name: str,
        scene_number: int,
        scene_title: str = "",
        target_dimensions: tuple[int, int] = (1920, 1080),
        previous_images: list[ReferenceSceneImage] | None = None,
        story_visual_guidance: str = "",
    ) -> Path:
        """Generate and save a 16:9 PNG image conditioned on previous scene images."""
        contents = build_gemini_image_contents(
            visual_prompt,
            story_name=story_name,
            scene_number=scene_number,
            scene_title=scene_title,
            previous_images=previous_images,
            story_visual_guidance=story_visual_guidance,
        )
        text_prompt = build_image_prompt(
            visual_prompt,
            story_name=story_name,
            scene_number=scene_number,
            scene_title=scene_title,
            has_reference_images=bool(previous_images),
            story_visual_guidance=story_visual_guidance,
        )
        ref_count = sum(1 for p in contents if not isinstance(p, str))

        last_exc: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                if self.model.lower().startswith("imagen"):
                    image_bytes = self._generate_via_imagen(text_prompt, previous_images=previous_images)
                    self.last_usage = estimate_image_usage(
                        text_prompt, image_size=self.image_size, reference_images_count=0
                    )
                else:
                    image_bytes, usage = self._generate_via_gemini(contents)
                    self.last_usage = usage or estimate_image_usage(
                        text_prompt, image_size=self.image_size, reference_images_count=ref_count
                    )
                return normalize_and_save_16_9_image(image_bytes, output_path, target_dimensions)
            except Exception as exc:
                last_exc = exc
                if attempt >= self.max_retries:
                    break
                delay = self._compute_retry_delay(exc, attempt)
                logger.warning(
                    "Image generation attempt %d/%d for scene %d failed (%s); retrying in %.1fs...",
                    attempt,
                    self.max_retries,
                    scene_number,
                    "429 RESOURCE_EXHAUSTED" if _is_rate_limit_error(exc) else exc,
                    delay,
                )
                time.sleep(delay)

        raise RuntimeError(
            f"Image generation failed for scene {scene_number} after {self.max_retries} attempts: {last_exc}"
        ) from last_exc

    def generate_end_screen(
        self,
        story_name: str,
        output_path: Path,
        *,
        reference_template_path: Path | None = None,
        story_scene_images: list[ReferenceSceneImage] | None = None,
        target_dimensions: tuple[int, int] = (1920, 1080),
    ) -> Path:
        """Generate the 16:9 branded horror end screen with story_name on the left bloodied window."""
        selected_scenes = select_reference_images(list(story_scene_images or []), window=2)
        contents = build_end_screen_contents(
            story_name,
            reference_template_path=reference_template_path,
            story_scene_images=selected_scenes,
        )
        text_prompt = build_end_screen_prompt(
            story_name,
            has_template=False,
            has_story_scenes=bool(selected_scenes),
        )
        ref_count = sum(1 for p in contents if not isinstance(p, str))

        last_exc: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                if self.model.lower().startswith("imagen"):
                    image_bytes = self._generate_via_imagen(text_prompt, previous_images=selected_scenes)
                    self.last_usage = estimate_image_usage(
                        text_prompt, image_size=self.image_size, reference_images_count=0
                    )
                else:
                    image_bytes, usage = self._generate_via_gemini(contents)
                    self.last_usage = usage or estimate_image_usage(
                        text_prompt, image_size=self.image_size, reference_images_count=ref_count
                    )
                return normalize_and_save_16_9_image(image_bytes, output_path, target_dimensions)
            except Exception as exc:
                last_exc = exc
                if attempt >= self.max_retries:
                    break
                delay = self._compute_retry_delay(exc, attempt)
                logger.warning(
                    "End screen generation attempt %d/%d failed (%s); retrying in %.1fs...",
                    attempt,
                    self.max_retries,
                    "429 RESOURCE_EXHAUSTED" if _is_rate_limit_error(exc) else exc,
                    delay,
                )
                time.sleep(delay)

        raise RuntimeError(
            f"End screen generation failed after {self.max_retries} attempts: {last_exc}"
        ) from last_exc

    def generate_thumbnail(
        self,
        story_name: str,
        output_path: Path,
        *,
        thumbnail_spec: ThumbnailSpec | None = None,
        reference_template_path: Path | None = None,
        story_scene_images: list[ReferenceSceneImage] | None = None,
        target_dimensions: tuple[int, int] = (1920, 1080),
    ) -> Path:
        """Generate the 16:9 branded YouTube horror thumbnail."""
        selected_scenes = select_reference_images(list(story_scene_images or []), window=3)
        contents = build_thumbnail_contents(
            story_name,
            thumbnail_spec=thumbnail_spec,
            reference_template_path=reference_template_path,
            story_scene_images=selected_scenes,
        )
        text_prompt = build_thumbnail_prompt(
            story_name,
            thumbnail_spec=thumbnail_spec,
            has_template=False,
            has_story_scenes=bool(selected_scenes),
        )
        ref_count = sum(1 for p in contents if not isinstance(p, str))

        last_exc: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                if self.model.lower().startswith("imagen"):
                    image_bytes = self._generate_via_imagen(text_prompt, previous_images=selected_scenes)
                    self.last_usage = estimate_image_usage(
                        text_prompt, image_size=self.image_size, reference_images_count=0
                    )
                else:
                    image_bytes, usage = self._generate_via_gemini(contents)
                    self.last_usage = usage or estimate_image_usage(
                        text_prompt, image_size=self.image_size, reference_images_count=ref_count
                    )
                return normalize_and_save_16_9_image(image_bytes, output_path, target_dimensions)
            except Exception as exc:
                last_exc = exc
                if attempt >= self.max_retries:
                    break
                delay = self._compute_retry_delay(exc, attempt)
                logger.warning(
                    "Thumbnail generation attempt %d/%d failed (%s); retrying in %.1fs...",
                    attempt,
                    self.max_retries,
                    "429 RESOURCE_EXHAUSTED" if _is_rate_limit_error(exc) else exc,
                    delay,
                )
                time.sleep(delay)

        raise RuntimeError(
            f"Thumbnail generation failed after {self.max_retries} attempts: {last_exc}"
        ) from last_exc
