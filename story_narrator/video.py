"""FFmpeg-based 16:9 video stitcher for combining scene images, narration, and optional SFX."""

from __future__ import annotations

import logging
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class VideoSegment:
    """One timed visual segment to stitch into the final video."""

    image_path: Path
    duration_sec: float
    label: str = ""


@dataclass(frozen=True)
class SFXTrack:
    """Optional local SFX audio clip positioned at an absolute timestamp."""

    audio_path: Path
    start_sec: float
    volume: float = 0.22


def resolve_ffmpeg_executable() -> str:
    """Locate ffmpeg binary from system PATH or bundled imageio-ffmpeg."""
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg

    try:
        import imageio_ffmpeg  # type: ignore[import-untyped]

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise RuntimeError(
            "FFmpeg executable not found on PATH and imageio-ffmpeg could not provide one. "
            "Install ffmpeg (e.g. `brew install ffmpeg`) or `pip install imageio-ffmpeg`."
        ) from exc


def stitch_video(
    segments: list[VideoSegment],
    narration_audio_path: Path,
    output_video_path: Path,
    *,
    dimensions: tuple[int, int] = (1920, 1080),
    fps: int = 24,
    crossfade_seconds: float = 0.5,
    sfx_tracks: list[SFXTrack] | None = None,
) -> Path:
    """Stitch timed 16:9 images and narration WAV (plus optional SFX) into an H.264 MP4."""
    if not segments:
        raise ValueError("At least one VideoSegment is required to stitch a video.")
    if not narration_audio_path.exists():
        raise FileNotFoundError(f"Narration audio file not found: {narration_audio_path}")

    for seg in segments:
        if not seg.image_path.exists():
            raise FileNotFoundError(f"Scene image file not found: {seg.image_path}")
        if seg.duration_sec <= 0:
            raise ValueError(f"Segment '{seg.label}' must have positive duration, got {seg.duration_sec}")

    ffmpeg = resolve_ffmpeg_executable()
    output_video_path.parent.mkdir(parents=True, exist_ok=True)

    width, height = dimensions
    total_duration = sum(s.duration_sec for s in segments)
    n = len(segments)

    # Determine safe crossfade duration (must be strictly less than every segment duration)
    min_seg_dur = min(s.duration_sec for s in segments)
    eff_cf = 0.0
    if n > 1 and crossfade_seconds > 0:
        eff_cf = min(crossfade_seconds, max(0.0, min_seg_dur / 3.0))
        if eff_cf < 0.05:
            eff_cf = 0.0

    cmd: list[str] = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error"]

    # Add each scene image as a looped still input
    for idx, seg in enumerate(segments):
        # Extend non-final clips by eff_cf so xfade overlap yields exact total_duration
        clip_len = seg.duration_sec + (eff_cf if (eff_cf > 0 and idx < n - 1) else 0.0)
        cmd.extend([
            "-loop", "1",
            "-framerate", str(fps),
            "-t", f"{clip_len:.3f}",
            "-i", str(seg.image_path),
        ])

    # Narration audio input index is `n`
    narration_input_idx = n
    cmd.extend(["-i", str(narration_audio_path)])

    # Optional SFX tracks start at input index `n + 1`
    valid_sfx = [t for t in (sfx_tracks or []) if t.audio_path.exists()]
    for track in valid_sfx:
        cmd.extend(["-i", str(track.audio_path)])

    # Build filter_complex
    filter_parts: list[str] = []

    # Normalize every image stream to exact WxH, constant fps, yuv420p, and uniform timebase
    for idx in range(n):
        filter_parts.append(
            f"[{idx}:v]"
            f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=black,"
            f"setsar=1,fps={fps},format=yuv420p,settb=1/{fps}"
            f"[v{idx}]"
        )

    if n == 1:
        video_chain_label = "v0"
    elif eff_cf > 0:
        # Chain xfade transitions so each transition begins cleanly at cumulative timeline boundary
        prev_label = "v0"
        cumulative_offset = 0.0
        for idx in range(1, n):
            cumulative_offset += segments[idx - 1].duration_sec
            out_label = f"xf{idx}"
            filter_parts.append(
                f"[{prev_label}][v{idx}]"
                f"xfade=transition=fade:duration={eff_cf:.3f}:offset={cumulative_offset:.3f}"
                f"[{out_label}]"
            )
            prev_label = out_label
        video_chain_label = prev_label
    else:
        concat_inputs = "".join(f"[v{idx}]" for idx in range(n))
        filter_parts.append(f"{concat_inputs}concat=n={n}:v=1:a=0[vcat]")
        video_chain_label = "vcat"

    # Subtle fade-in from black at start and fade-out to black at end
    fade_in_dur = min(0.6, total_duration / 4.0)
    fade_out_dur = min(1.2, total_duration / 4.0)
    fade_out_start = max(0.0, total_duration - fade_out_dur)
    filter_parts.append(
        f"[{video_chain_label}]"
        f"fade=t=in:st=0:d={fade_in_dur:.3f},"
        f"fade=t=out:st={fade_out_start:.3f}:d={fade_out_dur:.3f}"
        f"[vout]"
    )

    # Audio graph: narration alone, or narration + optional positioned SFX tracks,
    # padded with silence (apad) so audio cleanly spans the full video/end-screen duration.
    if valid_sfx:
        filter_parts.append(f"[{narration_input_idx}:a]aresample=48000,aformat=channel_layouts=stereo[anarr]")
        mix_labels = ["[anarr]"]
        for s_idx, track in enumerate(valid_sfx):
            in_idx = narration_input_idx + 1 + s_idx
            delay_ms = max(0, int(round(track.start_sec * 1000)))
            lbl = f"asfx{s_idx}"
            filter_parts.append(
                f"[{in_idx}:a]aresample=48000,aformat=channel_layouts=stereo,"
                f"volume={track.volume:.3f},adelay={delay_ms}|{delay_ms}[{lbl}]"
            )
            mix_labels.append(f"[{lbl}]")
        filter_parts.append(
            f"{''.join(mix_labels)}amix=inputs={len(mix_labels)}:duration=first:"
            f"dropout_transition=2:normalize=0,apad[aout]"
        )
        audio_map = "[aout]"
    else:
        filter_parts.append(
            f"[{narration_input_idx}:a]aresample=48000,aformat=channel_layouts=stereo,apad[aout]"
        )
        audio_map = "[aout]"

    filter_complex = ";".join(filter_parts)

    cmd.extend([
        "-filter_complex", filter_complex,
        "-map", "[vout]",
        "-map", audio_map,
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "20",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "192k",
        "-ar", "48000",
        "-t", f"{total_duration:.3f}",
        "-movflags", "+faststart",
        str(output_video_path),
    ])

    logger.info(
        "Stitching %d visual segments (%.2fs total) at %dx%d -> %s",
        n,
        total_duration,
        width,
        height,
        output_video_path,
    )

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"FFmpeg video stitching failed (exit {proc.returncode}): {proc.stderr.strip()}"
        )

    return output_video_path
