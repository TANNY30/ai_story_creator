# StoryNarrator — AI Video Content Creation Pipeline Powered by Gemini

An end-to-end, production-oriented Python pipeline and HTTP service that transforms structured Hindi horror scripts into fully narrated, visually continuous **16:9 (1080p / 2K)** YouTube-ready videos — complete with branded end screens, high-CTR thumbnails, crash-resumable checkpoints, and a real-time token & INR cost telemetry dashboard.

---

## System Architecture

```mermaid
flowchart LR
    Input["input_story.txt\n(UTF-8 Hindi Script)"] --> Parse["1. Free Dry-Run Parser\n(story_narrator/parser.py)"]
    Parse --> Ckpt["2. Checkpoint & Asset Resolver\n(logging/<story>_checkpoint.json)"]

    Ckpt --> Audio["3A. Audio Track (Thread 1)\nGemini Flash TTS\n• Scene 1..N + Ending WAVs\n• Raw PCM -> RIFF WAV\n• Auto-chunking on Devanagari '।'"]
    Ckpt --> Images["3B. Image Track (Thread 2)\nGemini Flash Image (Nano Banana 2)\n• Sequential Scene 1..N (16:9 2K)\n• Anchor + Sliding-Window Refs\n• Branded End Screen & Thumbnail"]

    Audio --> Stitch["4. Local FFmpeg Stitcher\n(audio_sync / timeline)\n• Exact per-scene audio lock\n• Crossfades, fade-in/out, apad\n• Optional SFX bed mixing"]
    Images --> Stitch

    Audio -. "Live usage_metadata\n+ checkpoint flush" .-> Dash["Live Telemetry Dashboard\nhttp://localhost:8000/dashboard\n• Audio vs Image Tokens\n• Scene Context Window Curve\n• Live USD -> INR Pricing"]
    Images -. "Live usage_metadata\n+ checkpoint flush" .-> Dash

    Stitch --> Out["Deliverables\n• output/<story>/story_video.mp4\n• images_generated/<story>/*.png\n• thumbnails/<story>/thumbnail.png\n• output/<story>/dashboard.html"]
```

---

## Core Engineering Capabilities

| Capability | Design & Implementation |
| :--- | :--- |
| **Parallel Dual-Track Generation** | Audio synthesis (`TTS_MODEL`) and visual generation (`IMAGE_MODEL`) execute concurrently in dedicated worker threads (`ThreadPoolExecutor(max_workers=2)`), each with its own authenticated `genai.Client`, cutting wall-clock latency roughly in half. |
| **Cross-Scene Visual Continuity** | Scenes render sequentially inside the image track using a multimodal **anchor + sliding-window** reference strategy (`IMAGE_CONTEXT_WINDOW=3`): Scene 1 anchors character/world identity while the latest frames preserve shot-to-shot continuity (lighting, outfits, props, vehicles). |
| **Branded End Screen & Thumbnail** | Dedicated multimodal pipelines condition on local layout templates (`assets/end_screen_reference.jpg`, `assets/thumbnail_reference.jpg`) plus generated story scenes to keep fixed series branding (`हॉरर सीरीज़`, `LIKE & SUBSCRIBE`, bloodied dripping windows, `पूरी कहानी`) while injecting each story's title, characters, and climax imagery. |
| **Frame-Exact Audio-Visual Sync** | Defaults to `SYNC_MODE=audio_sync`: each `scene_XX.png` stays on screen for the exact spoken duration of `scene_XX.wav` (plus inter-scene suspense pause), switching cleanly only when the next scene's audio begins. `end_screen.png` plays across `Ending narration` with FFmpeg `apad` silence padding and smooth fade-out. |
| **Idempotent Checkpointing & Resume** | Every completed audio WAV and scene PNG is persisted atomically to `logging/<story_slug>_checkpoint.json` and reused automatically on retries/re-runs. If a parallel track fails (e.g., transient `429`), the pipeline drains the sibling track cleanly so zero completed work is lost. |
| **Adaptive Rate-Limit Resilience** | Differentiates `429 RESOURCE_EXHAUSTED` from transient errors — applying longer RPM cooldowns (`RATE_LIMIT_BACKOFF_SECONDS`, up to `MAX_RETRIES=5`) plus configurable inter-call pacing (`IMAGE_CALL_DELAY_SECONDS`). |
| **Zero-Secret GCP Vertex AI Auth** | Authenticates to Vertex AI (`location=global`) via keyless `gcloud` Application Default Credentials with automatic service account impersonation (or optional JSON key file / API key fallback). Model IDs are loaded strictly from `.env` — never hardcoded in Python source. |
| **Offline-First Local Re-Stitching** | Lazy GenAI client initialization ensures re-stitching a story whose audio and images already exist on disk makes **zero** GCP auth or LLM API calls (**₹0.00**). |

---

## Real-Time Telemetry & Usage Dashboard

Every execution streams live per-stage telemetry to **`http://localhost:8000/dashboard`** (launched automatically by `./run_all.sh`) and writes a self-contained offline snapshot to **`output/<story_date>/dashboard.html`**.

![StoryNarrator Live Telemetry & Context Window Dashboard](docs/dashboard_preview.jpg)

### Production Telemetry Snapshot (Real 8-Scene Hindi Horror Run)
From the live production run captured above (`आख़िरी बस — टिकट नंबर ०`, 8 scenes + Ending Narration + End Screen + Thumbnail, ~21 min audio, 2K 16:9 image tier):
- **Total Tokens Used:** `87,182` (`Audio: 38,366 tok` · `Images: 48,816 tok`)
- **Total Full-Story Cost:** **`₹145.19`** (`Audio: ₹55.81` · `Images: ₹89.38`)
- **Bounded Context Window Growth:** Multimodal input context starts at `173 tok` (Scene 1, 0 refs), ramps to `554 tok` (Scene 2, 1 ref) and `2,692 tok` (Scene 3, 2 refs), then **plateaus cleanly at `~3,866 tok`** across Scenes 4–8 (capped by `IMAGE_CONTEXT_WINDOW=3`), peaking at `5,184 tok` (4.0% of limit) for the 4-reference Thumbnail.
- **Zero-Cost Cached Re-Stitching:** Re-running the pipeline after assets complete shows `This Run: ₹0.00 (0 tok)` and `Prior Run Cached: ₹145.19 (87,182 tok)` in **`0.56s`** before FFmpeg stitches locally — preserving full historical visibility without re-spending a single rupee.

### What the Dashboard Tracks
1. **Top Totals Strip:** Instant view of **Total Tokens Used** and **Total Cost Incurred (INR `₹`)** with live Audio vs. Image and This-Run vs. Prior-Run Cached splits.
2. **Live `LLM CALLS` Status Badge:** Transitions automatically from **`LLM CALLS: RUNNING`** → **`LLM CALLS: ENDED`** the moment both parallel model tracks finish (even while FFmpeg renders locally), or **`LLM CALLS: FAILED`** on error.
3. **Live USD → INR Exchange Rate:** Automatically fetches the current `USD → INR` FX rate (1-hour in-memory cache with safe offline fallback; also exposed at `GET /api/fx`) and displays **all** costs in Indian Rupees (`₹`).
4. **Separate Modality Charts (All Scenes Visible on One Page):**
   - **Audio (TTS) Input vs. Output Tokens** (`Y`: Token Count, `X`: `Scene 1..N`, `Ending Narration`).
   - **Image Input vs. Output Tokens** (`Y`: Token Count, `X`: `Scene 1..N`, `End Screen`, `Thumbnail`).
   - **Context Window Size Scene by Scene** (`Y`: Current Context Tokens Sent, `X`: all scenes + Ending + End Screen + Thumbnail), visualizing exactly how multimodal reference images grow the image context window across scenes against model ceilings.
5. **Full-Story Cached Telemetry:** When resuming an unfinished run, reused stages are marked **`Cached (Prev Run)`** (and rendered with dashed bars) while **preserving their prior-run token counts and INR cost** from `logging/<story>_checkpoint.json` — giving you both the **true full-story cost** and the **incremental cost of the current run**.
6. **Parallel Execution Speedup:** Compares `audio_track_sec`, `image_track_sec`, and `total_wall_sec` to quantify exact time saved via parallel generation.

---

## Prerequisites & Setup

### 1. Python Environment
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
*(FFmpeg is auto-detected from system `PATH` or provided automatically via bundled `imageio-ffmpeg`.)*

### 2. GCP Authentication (Default: Keyless Vertex AI Service Account)
The service defaults to Vertex AI (`AUTH_MODE=vertex_ai`) targeting project `example-tanmay-dev` (`location=global`) and service account `content-creation-522@example-tanmay-dev.iam.gserviceaccount.com`. **No `GEMINI_API_KEY` is required in Vertex AI mode.**

```bash
gcloud config set project example-tanmay-dev
gcloud auth application-default login
```

Ensure in GCP project `example-tanmay-dev`:
- APIs enabled: `aiplatform.googleapis.com` and `iamcredentials.googleapis.com`.
- Service account has **`roles/aiplatform.user`**.
- Your `gcloud` user has **`roles/iam.serviceAccountTokenCreator`** on the service account.

*(Alternatives: set `GOOGLE_APPLICATION_CREDENTIALS=secrets/<key>.json` for key-file auth, or `AUTH_MODE=api_key` + `GEMINI_API_KEY=...` for the Gemini Developer API.)*

### 3. Environment Configuration (`.env`)
Copy [`.env.example`](./.env.example) to `.env` in the project root. **`TTS_MODEL` and `IMAGE_MODEL` must be defined in `.env`** (no model IDs are hardcoded in Python files):

```bash
cp .env.example .env
```

| Variable | Example / Default | Purpose |
| :--- | :--- | :--- |
| `AUTH_MODE` | `vertex_ai` | `vertex_ai` (GCP service account) or `api_key`. |
| `GCP_PROJECT` | `example-tanmay-dev` | GCP Project ID for Vertex AI billing & quotas. |
| `GCP_LOCATION` | `global` | Vertex AI endpoint (`global` for Gemini 3.1 models). |
| `GCP_SERVICE_ACCOUNT` | `content-creation-522@example-tanmay-dev.iam.gserviceaccount.com` | Target service account email for Vertex AI calls. |
| `TTS_MODEL` | `gemini-3.1-flash-tts-preview` | **Required in `.env`.** Gemini TTS model ID. |
| `TTS_VOICE` | `Algenib` | Prebuilt Gemini TTS voice name. |
| `IMAGE_MODEL` | `gemini-3.1-flash-image` | **Required in `.env`.** Nano Banana 2 (`gemini-3.1-flash-image`), Lite (`gemini-3.1-flash-lite-image`), v1 (`gemini-2.5-flash-image`), or Imagen. |
| `IMAGE_SIZE` | `2K` | Image generation resolution tier (`1K` for cheap drafts, `2K` for final renders, `4K`). |
| `IMAGE_CONTEXT_WINDOW` | `3` | Max previous scene images attached as continuity context (`0` disables). |
| `SYNC_MODE` | `audio_sync` | `audio_sync` (exact per-scene audio lock) or `timeline` (script timestamps). |
| `VIDEO_RESOLUTION` | `1080p` | Final 16:9 MP4 resolution: `1080p` (`1920x1080`) or `2k` (`2560x1440`). |
| `PARALLEL_GENERATION` | `true` | Run Audio and Image tracks concurrently in parallel threads. |
| `MAX_RETRIES` | `5` | Retry attempts per API call. |
| `RATE_LIMIT_BACKOFF_SECONDS` | `15.0` | Base cooldown (seconds) on `429 RESOURCE_EXHAUSTED` (scales linearly up to 90s). |
| `IMAGE_CALL_DELAY_SECONDS` | `4.0` | Pacing delay (seconds) between new image API calls to avoid RPM spikes. |
| `ENABLE_END_SCREEN` | `true` | Generate and append branded horror end screen. |
| `ENABLE_THUMBNAIL` | `true` | Generate branded 16:9 YouTube thumbnail. |
| `INPUT_STORY_FILE` | `input_story.txt` | Default root input story script read automatically on run. |

---

## Input Story Contract (`input_story.txt`)

Place your UTF-8 Hindi story script in [`input_story.txt`](./input_story.txt) in the project root (see [`sample_story.txt`](./sample_story.txt) for a full 8-scene reference).

```text
आख़िरी बस — टिकट नंबर ०

Scene 1 — सुनसान बस स्टॉप
00:00–01:30 | Opening hookNarration:

कल्पना कीजिए, रात के बारह बजे आप किसी सुनसान पहाड़ी रास्ते पर अकेले खड़े हैं...

Visual — Image 1: रात का सुनसान पहाड़ी बस स्टॉप, मूसलाधार बारिश, घना कोहरा, कबीर के सामने आती पुरानी बस।

SFX: ठंडी हवा, बारिश, दूर से आती बस की आवाज़, पुराने दरवाज़े की चरमराहट।

Scene 2 — टिकट नंबर ०
01:30–02:50 | First supernatural clueNarration:

बस के अंदर एक अजीब-सी गंध थी...

Visual — Image 2: पुरानी बस के अंदर पीली टिमटिमाती रोशनी, भयावह परिचालक और कबीर के हाथ में टिकट नंबर ०।

SFX: टिकट मशीन की खटाक, हल्की धड़कन, धीमी फुसफुसाहट।

4. Ending narration — Subscribe CTA

अगर आधी रात को किसी सुनसान रास्ते पर आपको ऐसी बस मिले, तो क्या आप उसमें बैठेंगे?
वीडियो को लाइक करें और हमारे चैनल को सब्सक्राइब करें। शुभ रात्रि!

Scene images and thumbnail — 16:9
The scene images should be free of promotional text, with the same characters and vintage bus throughout.

Thumbnail text:
- Top-left banner: हॉरर सीरीज़
- Main title in distressed white: आख़िरी बस
- Large blood-red lettering: टिकट नंबर ०
- Bottom banner: पूरी कहानी
The thumbnail's main visual is a terrified कबीर holding the cursed ticket, with the sinister दीनानाथ behind the cracked window of the ghost bus.
```

### Parser Guarantees
- **Line 1** (or `Story Name : <Title>`) becomes the story name — announced at the start of Scene 1 narration, rendered in the end screen's left bloodied window, and used for story-scoped folders.
- **Editorial Isolation:** Preambles, timestamps, `Opening hookNarration:` labels, `Visual — Image N:`, `SFX:`, scene dividers (`—————`), `Subscribe CTA` subtitles, and the `Scene images and thumbnail` block are strictly stripped and **never** sent to TTS.
- **Pacing Control:** Devanagari poorna viram (`।`), dialogue quotes, and ellipses (`...`) are preserved verbatim for slow, eerie midnight-radio pauses. Long scenes auto-chunk cleanly on Devanagari sentence boundaries.

---

## How to Run

### 1. Recommended One-Command Runner (`./run_all.sh`)
Validates `input_story.txt` for free (exiting immediately on any parse error), inspects `logging/` checkpoints to resume any incomplete scenes/images, launches the live dashboard at `http://localhost:8000/dashboard`, and executes parallel audio + image generation + FFmpeg stitching:

```bash
# Run (or automatically resume from last checkpoint if previously interrupted):
./run_all.sh

# Render in 2K (2560x1440) resolution:
./run_all.sh --resolution 2k

# Re-stitch already-generated audio & images in exact audio sync (0 API calls, ₹0.00):
./run_all.sh --sync-mode audio_sync

# Force a clean start from Scene 1 for the current story (other stories stay untouched):
./run_all.sh --fresh

# Run against a custom story file or custom dashboard port:
DASHBOARD_PORT=8080 ./run_all.sh sample_story.txt
```

### 2. Inspect Script or Checkpoint Status (Free, Zero API Calls)
```bash
# Dry-run parse input_story.txt into structured JSON:
.venv/bin/python run.py parse

# Check completed vs. pending audio & image stages under logging/:
.venv/bin/python run.py status
```

### 3. Run as a FastAPI HTTP Service
```bash
.venv/bin/python -m story_narrator serve --host 0.0.0.0 --port 8000
```

| Endpoint | Method | Purpose |
| :--- | :--- | :--- |
| `/dashboard` | `GET` | Live multi-run token, context-window, and INR cost dashboard |
| `/api/runs` & `/api/runs/{run_id}` | `GET` | Raw JSON manifests and per-stage usage telemetry |
| `/api/fx` | `GET` | Live USD → INR exchange rate used by the dashboard |
| `/health` | `GET` | Auth mode, GCP project/SA, models, input path, and FFmpeg status |
| `/parse` | `POST` | Validate script JSON (or root `input_story.txt` when `{}`) |
| `/generate` | `POST` | Generate video synchronously or in background (`"async_mode": true`) |
| `/generate/file` | `POST` | Upload a UTF-8 `.txt` script via multipart form |
| `/jobs` & `/jobs/{job_id}` | `GET` | Track async background job stage & output paths |

---

## Output Directory Structure

Every story gets its own NFC-normalized story-titled folders across runs — previous stories are never overwritten:

```text
images_generated/<storyname_date>/
├── scene_01.png ... scene_08.png   # 16:9 1080p/2K visually continuous scene frames
└── end_screen.png                  # Branded horror end screen (Story Name on left window)

thumbnails/<storyname_date>/
└── thumbnail.png                   # 16:9 branded YouTube horror thumbnail

output/<storyname_date>/
├── story_video.mp4                 # Final H.264/AAC 16:9 MP4 synced to scene audio
├── dashboard.html                  # Standalone offline interactive telemetry dashboard
├── narration.wav                   # Master stitched Hindi horror narration
├── manifest.json                   # Timelines, asset paths, SFX cues, LLM status, token & INR telemetry
├── script.txt                      # Snapshot of input script used for this run
└── audio/
    ├── scene_01.wav ... scene_08.wav
    └── ending.wav

logging/
├── <storyname>_checkpoint.json     # Atomic per-stage checkpoint & prior-run usage cache
├── <storyname>_run.log             # Persistent execution & retry audit log
└── dashboard_server.log            # Local FastAPI dashboard server log
```

---

## Security & Git Hygiene

[`.gitignore`](./.gitignore) enforces strict separation between source code and local secrets/media:
- **Credentials never committed:** `.env`, `.env.*` (except `.env.example`), `secrets/`, `*.key`, `*.pem`, `*credentials*.json`, `*secret*.json`, `*service-account*.json`.
- **Media & runtime artifacts never committed:** `assets/`, `images_generated/`, `thumbnails/`, `output/`, `logging/`, and all image/video/audio extensions (`*.png`, `*.jpg`, `*.jpeg`, `*.webp`, `*.gif`, `*.mp4`, `*.mov`, `*.mkv`, `*.avi`, `*.webm`, `*.wav`, `*.mp3`, `*.m4a`, `*.flac`, `*.ogg`). Only the single README documentation screenshot (`!docs/dashboard_preview.jpg`) is explicitly allowlisted.

---

## Testing & Verification

```bash
.venv/bin/pytest -v
```

The test suite (33 automated tests) validates script parsing (including full 8-scene Hindi Devanagari scripts), raw PCM→WAV conversion & chunking, cross-scene multimodal reference windowing, end-screen & thumbnail template conditioning, `429` rate-limit backoff, parallel thread execution, mid-run crash checkpointing & Scene-3 resume, real FFmpeg `.mp4` stitching, FastAPI endpoints, live INR dashboard rendering, and `.gitignore` exclusions.
