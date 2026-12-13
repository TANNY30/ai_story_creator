"""Google GenAI client factory supporting GCP Vertex AI Service Account auth and API key auth."""

from __future__ import annotations

import logging
from pathlib import Path

import google.auth
from google import genai
from google.auth import impersonated_credentials
from google.auth.credentials import Credentials
from google.oauth2 import service_account

from story_narrator.config import Settings

logger = logging.getLogger(__name__)

CLOUD_PLATFORM_SCOPES = ["https://www.googleapis.com/auth/cloud-platform"]


def build_vertex_credentials(settings: Settings) -> Credentials:
    """Resolve GCP credentials acting as the configured service account.

    Supports two workflows seamlessly:
    1. Service account JSON key file via GOOGLE_APPLICATION_CREDENTIALS (e.g. secrets/sa.json).
    2. Keyless Application Default Credentials (`gcloud auth application-default login`)
       with automatic service account impersonation of `settings.gcp_service_account`.
    """
    target_sa = settings.gcp_service_account.strip()
    key_path_str = settings.google_application_credentials.strip()

    if key_path_str:
        key_path = Path(key_path_str)
        if not key_path.is_file():
            raise FileNotFoundError(
                f"GOOGLE_APPLICATION_CREDENTIALS file not found: {key_path}"
            )
        creds = service_account.Credentials.from_service_account_file(
            str(key_path),
            scopes=CLOUD_PLATFORM_SCOPES,
        )
        key_email = getattr(creds, "service_account_email", "") or ""
        if target_sa and key_email.lower() != target_sa.lower():
            logger.info(
                "Impersonating service account %s using key principal %s",
                target_sa,
                key_email,
            )
            return impersonated_credentials.Credentials(
                source_credentials=creds,
                target_principal=target_sa,
                target_scopes=CLOUD_PLATFORM_SCOPES,
            )
        logger.info("Authenticated with service account key file: %s", key_email or key_path)
        return creds

    # Keyless ADC flow (gcloud auth application-default login / GCE / Cloud Run)
    source_creds, detected_project = google.auth.default(scopes=CLOUD_PLATFORM_SCOPES)
    current_sa = (
        getattr(source_creds, "service_account_email", None)
        or getattr(source_creds, "signer_email", None)
        or ""
    )

    if target_sa and current_sa.lower() != target_sa.lower():
        logger.info(
            "Using ADC (detected project=%s) to impersonate service account %s",
            detected_project,
            target_sa,
        )
        return impersonated_credentials.Credentials(
            source_credentials=source_creds,
            target_principal=target_sa,
            target_scopes=CLOUD_PLATFORM_SCOPES,
        )

    logger.info(
        "Authenticated via ADC as %s (project=%s)",
        current_sa or "default credentials",
        settings.gcp_project,
    )
    return source_creds


def create_genai_client(settings: Settings) -> genai.Client:
    """Create a Google GenAI client using Vertex AI service account auth (default) or API key."""
    if settings.auth_mode == "api_key":
        if not settings.gemini_api_key:
            raise ValueError(
                "AUTH_MODE=api_key requires GEMINI_API_KEY to be set in .env or environment."
            )
        logger.info("Initializing Google GenAI client with API key authentication.")
        return genai.Client(api_key=settings.gemini_api_key)

    if not settings.gcp_project.strip():
        raise ValueError("GCP_PROJECT must be set when AUTH_MODE=vertex_ai.")

    creds = build_vertex_credentials(settings)
    logger.info(
        "Initializing Vertex AI GenAI client (project=%s, location=%s, service_account=%s)",
        settings.gcp_project,
        settings.gcp_location,
        settings.gcp_service_account,
    )
    return genai.Client(
        vertexai=True,
        project=settings.gcp_project,
        location=settings.gcp_location,
        credentials=creds,
    )
