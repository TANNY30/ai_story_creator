"""Unit tests for GCP Vertex AI service account authentication and GenAI client creation."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from story_narrator.auth import CLOUD_PLATFORM_SCOPES, build_vertex_credentials, create_genai_client
from story_narrator.config import Settings


def test_default_settings_target_requested_gcp_project_and_service_account():
    settings = Settings(_env_file=None)
    assert settings.auth_mode == "vertex_ai"
    assert settings.gcp_project == "example-tanmay-dev"
    assert settings.gcp_location == "global"
    assert settings.gcp_service_account == "content-creation-522@example-tanmay-dev.iam.gserviceaccount.com"
    # Model IDs must come from .env (no hardcoded model defaults in Python code)
    assert settings.tts_model == ""
    assert settings.image_model == ""


def test_create_genai_client_with_service_account_json_key_file(tmp_path: Path, monkeypatch):
    fake_key = tmp_path / "content-creation-522.json"
    fake_key.write_text("{}", encoding="utf-8")

    fake_creds = SimpleNamespace(
        service_account_email="content-creation-522@example-tanmay-dev.iam.gserviceaccount.com"
    )
    captured = {}

    def fake_from_file(path, scopes):
        captured["key_path"] = path
        captured["scopes"] = scopes
        return fake_creds

    def fake_client(**kwargs):
        captured["client_kwargs"] = kwargs
        return SimpleNamespace(**kwargs)

    monkeypatch.setattr(
        "story_narrator.auth.service_account.Credentials.from_service_account_file",
        fake_from_file,
    )
    monkeypatch.setattr("story_narrator.auth.genai.Client", fake_client)

    settings = Settings(
        _env_file=None,
        google_application_credentials=str(fake_key),
    )
    create_genai_client(settings)

    assert captured["key_path"] == str(fake_key)
    assert captured["scopes"] == CLOUD_PLATFORM_SCOPES
    assert captured["client_kwargs"] == {
        "vertexai": True,
        "project": "example-tanmay-dev",
        "location": "global",
        "credentials": fake_creds,
    }


def test_create_genai_client_with_keyless_adc_impersonation(monkeypatch):
    source_creds = SimpleNamespace(service_account_email="user@example.com")
    impersonated_creds = SimpleNamespace(impersonated=True)
    captured = {}

    monkeypatch.setattr(
        "story_narrator.auth.google.auth.default",
        lambda scopes: (source_creds, "example-tanmay-dev"),
    )

    def fake_impersonated(*, source_credentials, target_principal, target_scopes):
        captured["source_credentials"] = source_credentials
        captured["target_principal"] = target_principal
        captured["target_scopes"] = target_scopes
        return impersonated_creds

    def fake_client(**kwargs):
        captured["client_kwargs"] = kwargs
        return SimpleNamespace(**kwargs)

    monkeypatch.setattr("story_narrator.auth.impersonated_credentials.Credentials", fake_impersonated)
    monkeypatch.setattr("story_narrator.auth.genai.Client", fake_client)

    settings = Settings(_env_file=None, google_application_credentials="")
    create_genai_client(settings)

    assert captured["source_credentials"] is source_creds
    assert captured["target_principal"] == "content-creation-522@example-tanmay-dev.iam.gserviceaccount.com"
    assert captured["target_scopes"] == CLOUD_PLATFORM_SCOPES
    assert captured["client_kwargs"] == {
        "vertexai": True,
        "project": "example-tanmay-dev",
        "location": "global",
        "credentials": impersonated_creds,
    }


def test_missing_key_file_raises_clear_error(tmp_path: Path):
    settings = Settings(
        _env_file=None,
        google_application_credentials=str(tmp_path / "does_not_exist.json"),
    )
    with pytest.raises(FileNotFoundError):
        build_vertex_credentials(settings)


def test_api_key_fallback_mode(monkeypatch):
    captured = {}
    monkeypatch.setattr(
        "story_narrator.auth.genai.Client",
        lambda **kwargs: captured.update(kwargs) or SimpleNamespace(**kwargs),
    )

    settings = Settings(_env_file=None, auth_mode="api_key", gemini_api_key="demo-key")
    create_genai_client(settings)
    assert captured == {"api_key": "demo-key"}
