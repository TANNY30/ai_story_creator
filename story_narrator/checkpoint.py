"""Persistent per-story checkpoint and logging under logging/ for seamless crash/429 resume."""

from __future__ import annotations

import json
import logging
import re
import threading
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_UNSAFE_PATH_CHARS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')
_WHITESPACE_RE = re.compile(r"\s+")
_MULTI_UNDERSCORE_RE = re.compile(r"_+")


def story_slug(story_name: str, max_len: int = 80) -> str:
    """Create a normalized, filesystem-safe slug for checkpoint and log filenames."""
    normalized = unicodedata.normalize("NFC", story_name.strip())
    cleaned = _UNSAFE_PATH_CHARS_RE.sub("_", normalized)
    cleaned = _WHITESPACE_RE.sub("_", cleaned)
    cleaned = _MULTI_UNDERSCORE_RE.sub("_", cleaned).strip("._")
    if not cleaned:
        cleaned = "story"
    return cleaned[:max_len].rstrip("._") or "story"


class CheckpointManager:
    """Thread-safe JSON checkpoint manager stored under logging/<story_slug>_checkpoint.json."""

    def __init__(self, logging_dir: Path, story_name: str) -> None:
        self.logging_dir = Path(logging_dir)
        self.story_name = story_name
        self.slug = story_slug(story_name)
        self.checkpoint_path = self.logging_dir / f"{self.slug}_checkpoint.json"
        self.log_path = self.logging_dir / f"{self.slug}_run.log"
        self._lock = threading.Lock()
        self.state: dict[str, Any] = self._load_or_init()

    def _default_state(self) -> dict[str, Any]:
        return {
            "story_name": self.story_name,
            "story_slug": self.slug,
            "status": "new",
            "created_at": datetime.now().isoformat(),
            "last_updated": datetime.now().isoformat(),
            "output_dir": None,
            "images_dir": None,
            "thumbnails_dir": None,
            "completed_audio": {},
            "completed_images": {},
            "video_path": None,
            "last_error": None,
        }

    def _load_or_init(self) -> dict[str, Any]:
        if self.checkpoint_path.is_file():
            try:
                loaded = json.loads(self.checkpoint_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    base = self._default_state()
                    base.update(loaded)
                    base.setdefault("completed_audio", {})
                    base.setdefault("completed_images", {})
                    return base
            except Exception as exc:
                logger.warning("Could not parse checkpoint %s (%s); starting fresh.", self.checkpoint_path, exc)
        return self._default_state()

    @property
    def exists(self) -> bool:
        return self.checkpoint_path.is_file()

    def reset(self) -> None:
        """Clear prior checkpoint state to force a completely fresh run."""
        with self._lock:
            self.state = self._default_state()
            if self.checkpoint_path.exists():
                self.checkpoint_path.unlink()

    def _save_locked(self) -> None:
        self.logging_dir.mkdir(parents=True, exist_ok=True)
        self.state["last_updated"] = datetime.now().isoformat()
        tmp = self.checkpoint_path.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(self.state, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        tmp.replace(self.checkpoint_path)

    def start_run(
        self,
        *,
        output_dir: Path,
        images_dir: Path,
        thumbnails_dir: Path,
    ) -> None:
        with self._lock:
            self.state["status"] = "in_progress"
            self.state["output_dir"] = str(output_dir.resolve())
            self.state["images_dir"] = str(images_dir.resolve())
            self.state["thumbnails_dir"] = str(thumbnails_dir.resolve())
            self.state["last_error"] = None
            self._save_locked()

    def get_saved_dir(self, key: str) -> Path | None:
        """Return previously recorded output_dir / images_dir / thumbnails_dir if it still exists."""
        raw = self.state.get(key)
        if not raw:
            return None
        path = Path(raw)
        return path if path.is_dir() else None

    def get_completed_audio(self, stage_id: str) -> dict[str, Any] | None:
        with self._lock:
            return self.state.get("completed_audio", {}).get(stage_id)

    def get_completed_image(self, stage_id: str) -> dict[str, Any] | None:
        with self._lock:
            return self.state.get("completed_images", {}).get(stage_id)

    def mark_audio_done(
        self,
        stage_id: str,
        wav_path: Path,
        duration_sec: float,
        usage_dict: dict[str, Any] | None = None,
    ) -> None:
        with self._lock:
            self.state.setdefault("completed_audio", {})[stage_id] = {
                "path": str(wav_path.resolve()),
                "duration_sec": round(duration_sec, 4),
                "completed_at": datetime.now().isoformat(),
                "usage": usage_dict,
            }
            self._save_locked()

    def mark_image_done(
        self,
        stage_id: str,
        image_path: Path,
        usage_dict: dict[str, Any] | None = None,
    ) -> None:
        with self._lock:
            self.state.setdefault("completed_images", {})[stage_id] = {
                "path": str(image_path.resolve()),
                "completed_at": datetime.now().isoformat(),
                "usage": usage_dict,
            }
            self._save_locked()

    def mark_failed(self, error_message: str) -> None:
        with self._lock:
            self.state["status"] = "failed"
            self.state["last_error"] = error_message
            self._save_locked()

    def mark_completed(self, video_path: Path) -> None:
        with self._lock:
            self.state["status"] = "completed"
            self.state["video_path"] = str(video_path.resolve())
            self.state["last_error"] = None
            self._save_locked()

    def summary(self, expected_audio_ids: list[str], expected_image_ids: list[str]) -> dict[str, Any]:
        """Return resume status summary verifying both checkpoint entries and on-disk files."""
        with self._lock:
            done_audio = []
            pending_audio = []
            for sid in expected_audio_ids:
                rec = self.state.get("completed_audio", {}).get(sid)
                if rec and rec.get("path") and Path(rec["path"]).is_file() and Path(rec["path"]).stat().st_size > 44:
                    done_audio.append(sid)
                else:
                    pending_audio.append(sid)

            done_images = []
            pending_images = []
            for sid in expected_image_ids:
                rec = self.state.get("completed_images", {}).get(sid)
                if rec and rec.get("path") and Path(rec["path"]).is_file() and Path(rec["path"]).stat().st_size > 0:
                    done_images.append(sid)
                else:
                    pending_images.append(sid)

            return {
                "story_name": self.story_name,
                "story_slug": self.slug,
                "checkpoint_exists": self.checkpoint_path.is_file(),
                "checkpoint_path": str(self.checkpoint_path.resolve()),
                "log_path": str(self.log_path.resolve()),
                "status": self.state.get("status", "new"),
                "completed_audio": done_audio,
                "pending_audio": pending_audio,
                "completed_images": done_images,
                "pending_images": pending_images,
                "last_error": self.state.get("last_error"),
                "video_path": self.state.get("video_path"),
            }
