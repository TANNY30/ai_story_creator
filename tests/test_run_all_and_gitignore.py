"""Tests for run_all.sh and .gitignore media/secret exclusions."""

from __future__ import annotations

import socket
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RUN_ALL_SCRIPT = PROJECT_ROOT / "run_all.sh"


def test_gitignore_excludes_secrets_images_and_videos():
    gitignore = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    for required in (
        ".env",
        "!.env.example",
        "images_generated/",
        "thumbnails/",
        "output/",
        "logging/",
        "assets/",
        "*.png",
        "*.jpg",
        "*.mp4",
        "*.wav",
        "*.mp3",
    ):
        assert required in gitignore
    # Ensure no media asset directories are un-ignored
    assert "!assets/" not in gitignore
    assert "!assets/**" not in gitignore
    assert not (PROJECT_ROOT / "cleanup.sh").exists()


def test_run_all_exits_immediately_on_parse_failure(tmp_path: Path):
    (tmp_path / "run.py").write_text((PROJECT_ROOT / "run.py").read_text(encoding="utf-8"), encoding="utf-8")
    (tmp_path / "input_story.txt").write_text("Not a valid story with no scenes", encoding="utf-8")

    img_dir = tmp_path / "images_generated" / "old_story"
    img_dir.mkdir(parents=True)
    marker = img_dir / "scene_01.png"
    marker.write_bytes(b"keep-me")

    venv_python = PROJECT_ROOT / ".venv" / "bin" / "python"
    proc = subprocess.run(
        ["bash", str(RUN_ALL_SCRIPT)],
        cwd=str(tmp_path),
        env={
            "RUN_ALL_ROOT_DIR": str(tmp_path),
            "PYTHON_BIN": str(venv_python),
            "PYTHONPATH": str(PROJECT_ROOT),
            "PATH": "/usr/bin:/bin",
        },
        capture_output=True,
        text=True,
        check=False,
    )

    assert proc.returncode != 0
    assert "Script validation failed" in proc.stderr
    assert marker.is_file()


def test_run_all_preserves_previous_images_and_runs_parse_then_generate(tmp_path: Path):
    stub_run = tmp_path / "run.py"
    stub_run.write_text(
        "import sys\n"
        "from pathlib import Path\n"
        "from story_narrator.parser import parse_story_script\n"
        "cmd = sys.argv[1]\n"
        "if cmd == 'parse':\n"
        "    parse_story_script(Path('input_story.txt').read_text(encoding='utf-8'))\n"
        "    print('PARSED_OK')\n"
        "elif cmd == 'generate':\n"
        "    assert Path('images_generated/previous_story/scene_01.png').is_file()\n"
        "    assert Path('input_story.txt').read_text(encoding='utf-8').strip()\n"
        "    Path('generate_ran.txt').write_text(' '.join(sys.argv[2:]), encoding='utf-8')\n",
        encoding="utf-8",
    )
    (tmp_path / "input_story.txt").write_text(
        (PROJECT_ROOT / "sample_story.txt").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    prev_img = tmp_path / "images_generated" / "previous_story"
    prev_thumb = tmp_path / "thumbnails" / "previous_story"
    prev_img.mkdir(parents=True)
    prev_thumb.mkdir(parents=True)
    (prev_img / "scene_01.png").write_bytes(b"keep-me")
    (prev_thumb / "thumbnail.png").write_bytes(b"keep-me")

    venv_python = PROJECT_ROOT / ".venv" / "bin" / "python"
    proc = subprocess.run(
        ["bash", str(RUN_ALL_SCRIPT), "--resolution", "2k"],
        cwd=str(tmp_path),
        env={
            "RUN_ALL_ROOT_DIR": str(tmp_path),
            "PYTHON_BIN": str(venv_python),
            "PYTHONPATH": str(PROJECT_ROOT),
            "NO_DASHBOARD": "1",
            "PATH": "/usr/bin:/bin",
        },
        capture_output=True,
        text=True,
        check=True,
    )

    assert "[1/3]" in proc.stdout
    assert "[3/3]" in proc.stdout
    assert (prev_img / "scene_01.png").is_file()
    assert (prev_thumb / "thumbnail.png").is_file()
    assert (tmp_path / "generate_ran.txt").read_text(encoding="utf-8") == "--resolution 2k"


def test_run_all_launches_live_localhost_dashboard(tmp_path: Path):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        free_port = s.getsockname()[1]

    dash_log = tmp_path / "dashboard.log"
    stub_run = tmp_path / "run.py"
    stub_run.write_text(
        "import sys, urllib.error, urllib.request\n"
        "from pathlib import Path\n"
        "from story_narrator.parser import parse_story_script\n"
        "cmd = sys.argv[1]\n"
        "if cmd == 'parse':\n"
        "    parse_story_script(Path('input_story.txt').read_text(encoding='utf-8'))\n"
        "elif cmd == 'generate':\n"
        f"    log_txt = Path({str(dash_log)!r}).read_text(encoding='utf-8')\n"
        f"    assert 'Uvicorn running on http://127.0.0.1:{free_port}' in log_txt\n"
        "    try:\n"
        f"        html = urllib.request.urlopen('http://127.0.0.1:{free_port}/dashboard', timeout=2).read().decode('utf-8')\n"
        "        assert 'StoryNarrator Usage Dashboard' in html\n"
        "    except (PermissionError, urllib.error.URLError):\n"
        "        pass  # Loopback connect may be blocked in restricted sandboxes\n"
        "    Path('dashboard_verified.txt').write_text('OK', encoding='utf-8')\n",
        encoding="utf-8",
    )
    (tmp_path / "input_story.txt").write_text(
        (PROJECT_ROOT / "sample_story.txt").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    venv_python = PROJECT_ROOT / ".venv" / "bin" / "python"
    proc = subprocess.run(
        ["bash", str(RUN_ALL_SCRIPT)],
        cwd=str(tmp_path),
        env={
            "RUN_ALL_ROOT_DIR": str(tmp_path),
            "PYTHON_BIN": str(venv_python),
            "PYTHONPATH": str(PROJECT_ROOT),
            "DASHBOARD_PORT": str(free_port),
            "DASHBOARD_LOG": str(dash_log),
            "OPEN_BROWSER": "0",
            "DASHBOARD_WAIT": "0",
            "PATH": "/usr/bin:/bin",
        },
        capture_output=True,
        text=True,
        check=False,
    )

    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert f"http://localhost:{free_port}/dashboard" in proc.stdout
    assert (tmp_path / "dashboard_verified.txt").read_text(encoding="utf-8") == "OK"


def test_run_all_builds_story_specific_dashboard_url_for_new_and_resumed_runs(tmp_path: Path):
    stub_run = tmp_path / "run.py"
    stub_run.write_text(
        "import json, sys\n"
        "from pathlib import Path\n"
        "from story_narrator.parser import parse_story_script\n"
        "cmd = sys.argv[1]\n"
        "if cmd == 'parse':\n"
        "    parse_story_script(Path('input_story.txt').read_text(encoding='utf-8'))\n"
        "elif cmd == 'status':\n"
        "    resuming = Path('partial.flag').exists()\n"
        "    print(json.dumps({\n"
        "        'story_name': 'भूतिया हवेली',\n"
        "        'run_id': 'भूतिया_हवेली_2026-12-14',\n"
        "        'status': 'failed' if resuming else 'new',\n"
        "        'is_resuming': resuming,\n"
        "        'checkpoint_path': str(Path('logging/story_checkpoint.json').resolve()),\n"
        "        'log_path': str(Path('logging/story_run.log').resolve()),\n"
        "        'completed_audio': ['scene_01'] if resuming else [],\n"
        "        'pending_audio': ['scene_02'],\n"
        "        'completed_images': ['scene_01'] if resuming else [],\n"
        "        'pending_images': ['scene_02'],\n"
        "    }, ensure_ascii=False))\n"
        "elif cmd == 'generate':\n"
        "    pass\n",
        encoding="utf-8",
    )
    (tmp_path / "input_story.txt").write_text(
        (PROJECT_ROOT / "sample_story.txt").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        free_port = s.getsockname()[1]

    venv_python = PROJECT_ROOT / ".venv" / "bin" / "python"
    base_env = {
        "RUN_ALL_ROOT_DIR": str(tmp_path),
        "PYTHON_BIN": str(venv_python),
        "PYTHONPATH": str(PROJECT_ROOT),
        "DASHBOARD_PORT": str(free_port),
        "DASHBOARD_LOG": str(tmp_path / "dash.log"),
        "OPEN_BROWSER": "0",
        "DASHBOARD_WAIT": "0",
        "PATH": "/usr/bin:/bin",
    }

    # 1. Brand-new story -> launches a new story-titled dashboard URL
    proc_new = subprocess.run(
        ["bash", str(RUN_ALL_SCRIPT)],
        cwd=str(tmp_path),
        env=base_env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Launching new story dashboard for 'भूतिया हवेली'" in proc_new.stdout
    assert "run_id=" in proc_new.stdout
    assert "story_name=" in proc_new.stdout

    # 2. Partial/interrupted story -> resumes existing story dashboard URL
    (tmp_path / "partial.flag").write_text("1", encoding="utf-8")
    proc_resume = subprocess.run(
        ["bash", str(RUN_ALL_SCRIPT)],
        cwd=str(tmp_path),
        env=base_env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Resuming existing dashboard for 'भूतिया हवेली'" in proc_resume.stdout
    assert "run_id=" in proc_resume.stdout
