"""Command-line interface for StoryNarrator."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import unicodedata
from pathlib import Path

import uvicorn

from story_narrator.checkpoint import CheckpointManager
from story_narrator.config import Settings, get_settings
from story_narrator.models import GenerationOptions
from story_narrator.parser import parse_story_script
from story_narrator.pipeline import StoryNarratorPipeline, resolve_story_asset_dir

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def resolve_input_story_path(script_file: Path | None, settings: Settings) -> Path:
    """Resolve explicit script_file or default root input_story.txt."""
    if script_file is not None:
        return script_file

    configured = settings.input_story_file
    if configured.is_file():
        return configured

    root_candidate = PROJECT_ROOT / configured
    if root_candidate.is_file():
        return root_candidate

    return configured


def _add_generate_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "script_file",
        nargs="?",
        type=Path,
        default=None,
        help="Path to UTF-8 Hindi story script file (defaults to root input_story.txt).",
    )
    parser.add_argument(
        "--resolution",
        choices=["1080p", "2k"],
        default=None,
        help="16:9 video resolution: 1080p (1920x1080) or 2k (2560x1440).",
    )
    parser.add_argument(
        "--image-size",
        choices=["1K", "2K", "4K"],
        default=None,
        help="Image generation size tier sent to Gemini image model.",
    )
    parser.add_argument(
        "--image-context-window",
        type=int,
        default=None,
        help="Number of previous scene images passed as visual continuity context (default: 3, 0 disables).",
    )
    parser.add_argument(
        "--sync-mode",
        choices=["timeline", "audio_sync"],
        default=None,
        help="'timeline' uses script timestamps; 'audio_sync' matches each image to scene audio length.",
    )
    parser.add_argument(
        "--tts-model",
        default=None,
        help="Override TTS_MODEL from .env.",
    )
    parser.add_argument(
        "--voice",
        default=None,
        help="Override TTS_VOICE from .env.",
    )
    parser.add_argument(
        "--image-model",
        default=None,
        help="Override IMAGE_MODEL from .env.",
    )
    parser.add_argument(
        "--crossfade",
        type=float,
        default=None,
        help="Crossfade transition duration in seconds between scenes (0 disables).",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Base output directory (default: output -> creates output/[storyname_date]).",
    )
    parser.add_argument(
        "--images-dir",
        default=None,
        help="Root directory for generated images (default: images_generated -> images_generated/[storyname_date]).",
    )
    parser.add_argument(
        "--thumbnails-dir",
        default=None,
        help="Root directory for generated thumbnails (default: thumbnails -> thumbnails/[storyname_date]).",
    )
    parser.add_argument(
        "--no-end-screen",
        action="store_true",
        help="Disable generating and appending the branded horror end screen.",
    )
    parser.add_argument(
        "--no-thumbnail",
        action="store_true",
        help="Disable generating the YouTube thumbnail image.",
    )
    parser.add_argument(
        "--end-screen-duration",
        type=float,
        default=None,
        help="Minimum display duration in seconds for the end screen (default: 8.0).",
    )
    parser.add_argument(
        "--sfx-dir",
        default=None,
        help="Optional directory with local scene_01.wav/mp3 SFX files to mix softly under narration.",
    )
    parser.add_argument(
        "--single-pass-tts",
        action="store_true",
        help="Synthesize full narration in a single TTS request instead of per-scene.",
    )
    parser.add_argument(
        "--sequential",
        action="store_true",
        help="Disable parallel audio & image generation (run audio first, then images).",
    )
    parser.add_argument(
        "--regenerate-images",
        action="store_true",
        help="Regenerate images even if matching files already exist in this story's folder.",
    )
    parser.add_argument(
        "--regenerate-audio",
        action="store_true",
        help="Regenerate narration audio WAVs even if files already exist in this story's output/audio/ folder.",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Ignore/reset any existing checkpoint under logging/ and regenerate all scenes from Scene 1.",
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="story-narrator",
        description=(
            "Narrate Hindi horror stories with Gemini 3.1 Flash TTS and stitch 16:9 scene videos. "
            "When run with no subcommand, reads root input_story.txt and generates the video."
        ),
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable verbose debug logging.",
    )
    subparsers = parser.add_subparsers(dest="command", required=False)

    # parse subcommand
    p_parse = subparsers.add_parser(
        "parse",
        help="Parse a story script file (default: input_story.txt) and print extracted scenes.",
    )
    p_parse.add_argument(
        "script_file",
        nargs="?",
        type=Path,
        default=None,
        help="Path to UTF-8 Hindi story script file (defaults to root input_story.txt).",
    )

    # status subcommand
    p_status = subparsers.add_parser(
        "status",
        help="Inspect checkpoint and resume progress under logging/ for the current story.",
    )
    p_status.add_argument(
        "script_file",
        nargs="?",
        type=Path,
        default=None,
        help="Path to UTF-8 Hindi story script file (defaults to root input_story.txt).",
    )

    # generate subcommand
    p_gen = subparsers.add_parser(
        "generate",
        help="Narrate a story script (default: input_story.txt), generate 16:9 images, and stitch video.",
    )
    _add_generate_options(p_gen)

    # serve subcommand
    p_serve = subparsers.add_parser(
        "serve",
        help="Run the FastAPI HTTP service.",
    )
    p_serve.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0).")
    p_serve.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000).")
    p_serve.add_argument("--reload", action="store_true", help="Enable auto-reload for development.")

    return parser


def main(
    argv: list[str] | None = None,
    *,
    pipeline: StoryNarratorPipeline | None = None,
    settings: Settings | None = None,
) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    cfg = settings or (pipeline.settings if pipeline else get_settings())
    command = args.command or "generate"

    if command == "parse":
        script_path = resolve_input_story_path(getattr(args, "script_file", None), cfg)
        if not script_path.is_file():
            print(f"Error: Input story file not found: {script_path}", file=sys.stderr)
            return 1
        text = script_path.read_text(encoding="utf-8")
        parsed = parse_story_script(text)
        print(json.dumps(parsed.model_dump(mode="json"), ensure_ascii=False, indent=2))
        return 0

    if command == "status":
        script_path = resolve_input_story_path(getattr(args, "script_file", None), cfg)
        if not script_path.is_file():
            print(f"Error: Input story file not found: {script_path}", file=sys.stderr)
            return 1
        parsed = parse_story_script(script_path.read_text(encoding="utf-8"))
        ckpt = CheckpointManager(cfg.logging_dir, parsed.story_name)

        expected_audio = [f"scene_{s.number:02d}" for s in parsed.scenes if s.narration.strip()]
        if parsed.ending and parsed.ending.narration.strip():
            expected_audio.append("ending_narration")

        expected_images = [f"scene_{s.number:02d}" for s in parsed.scenes]
        if parsed.ending and parsed.ending.visual_prompt.strip():
            expected_images.append("ending_narration")
        if cfg.enable_end_screen:
            expected_images.append("end_screen")
        if cfg.enable_thumbnail:
            expected_images.append("thumbnail")

        # Also inspect on-disk story folders so pre-checkpoint runs (e.g. existing Scene 1-2 PNGs/WAVs) count as completed
        summary = ckpt.summary(expected_audio, expected_images)
        out_dir = ckpt.get_saved_dir("output_dir") or resolve_story_asset_dir(cfg.output_base_dir, parsed.story_name)
        img_dir = ckpt.get_saved_dir("images_dir") or resolve_story_asset_dir(cfg.images_output_dir, parsed.story_name)
        thumb_dir = ckpt.get_saved_dir("thumbnails_dir") or resolve_story_asset_dir(cfg.thumbnails_output_dir, parsed.story_name)

        for sid in list(summary["pending_audio"]):
            fname = "ending.wav" if sid == "ending_narration" else f"{sid}.wav"
            p = out_dir / "audio" / fname
            if p.is_file() and p.stat().st_size > 44:
                summary["pending_audio"].remove(sid)
                summary["completed_audio"].append(sid)

        for sid in list(summary["pending_images"]):
            if sid == "thumbnail":
                p = thumb_dir / "thumbnail.png"
            elif sid == "end_screen":
                p = img_dir / "end_screen.png"
            elif sid == "ending_narration":
                p = img_dir / "ending.png"
            else:
                p = img_dir / f"{sid}.png"
            if p.is_file() and p.stat().st_size > 0:
                summary["pending_images"].remove(sid)
                summary["completed_images"].append(sid)

        summary["run_id"] = unicodedata.normalize("NFC", out_dir.name)
        summary["output_dir"] = str(out_dir.resolve())
        summary["is_resuming"] = bool(summary["completed_audio"] or summary["completed_images"])

        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    if command == "generate":
        script_path = resolve_input_story_path(getattr(args, "script_file", None), cfg)
        if not script_path.is_file():
            print(f"Error: Input story file not found: {script_path}", file=sys.stderr)
            return 1
        logging.getLogger(__name__).info("Reading story script from: %s", script_path.resolve())
        text = script_path.read_text(encoding="utf-8")
        options = GenerationOptions(
            tts_model=getattr(args, "tts_model", None),
            tts_voice=getattr(args, "voice", None),
            image_model=getattr(args, "image_model", None),
            image_size=getattr(args, "image_size", None),
            image_context_window=getattr(args, "image_context_window", None),
            video_resolution=getattr(args, "resolution", None),
            video_crossfade_seconds=getattr(args, "crossfade", None),
            sync_mode=getattr(args, "sync_mode", None),
            output_base_dir=getattr(args, "output_dir", None),
            images_output_dir=getattr(args, "images_dir", None),
            thumbnails_output_dir=getattr(args, "thumbnails_dir", None),
            enable_end_screen=False if getattr(args, "no_end_screen", False) else None,
            end_screen_duration_seconds=getattr(args, "end_screen_duration", None),
            enable_thumbnail=False if getattr(args, "no_thumbnail", False) else None,
            sfx_dir=getattr(args, "sfx_dir", None),
            single_pass_tts=bool(getattr(args, "single_pass_tts", False)),
            parallel_generation=False if getattr(args, "sequential", False) else None,
            regenerate_images=True if getattr(args, "regenerate_images", False) else None,
            regenerate_audio=True if getattr(args, "regenerate_audio", False) else None,
            reset_checkpoint=bool(getattr(args, "fresh", False)),
        )
        runner = pipeline or StoryNarratorPipeline(settings=cfg)
        result = runner.run(text, options=options)
        print(json.dumps(result.model_dump(mode="json"), ensure_ascii=False, indent=2))
        return 0

    if command == "serve":
        uvicorn.run(
            "story_narrator.api:app",
            host=args.host,
            port=args.port,
            reload=args.reload,
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
