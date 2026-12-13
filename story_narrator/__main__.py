"""Allow running the service via `python -m story_narrator`."""

from story_narrator.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
