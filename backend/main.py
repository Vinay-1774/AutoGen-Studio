"""Starlette backend API for AutoGen-Studio.

Wraps the existing LangGraph slideshow workflow and serves generated
media assets (images, Hindi voiceover MP3, SRT subtitles, and MP4 video)
to the React.js frontend.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Route

# Ensure the project root is importable whether started from root or backend/
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

OUTPUT_DIR = (PROJECT_ROOT / "output").resolve()

load_dotenv(PROJECT_ROOT / ".env", override=True)

from app.workflow import run_workflow  # noqa: E402

MIN_CONTENT_LENGTH = 50


class GenerateRequest(BaseModel):
    """Request payload for slideshow generation."""

    content: str = Field(
        ...,
        description="Plain article or document text (at least 50 characters).",
    )


def _to_media_url(path_str: str | Path, cache_bust: int | None = None) -> str | None:
    """Convert a file path under output/ into a browser-accessible /api/media URL."""
    if not path_str:
        return None
    candidate = Path(path_str)
    if not candidate.is_absolute():
        candidate = (PROJECT_ROOT / candidate).resolve()
    else:
        candidate = candidate.resolve()

    try:
        rel_path = candidate.relative_to(OUTPUT_DIR)
    except ValueError:
        return None

    if not candidate.is_file():
        return None

    url = f"/api/media/{rel_path.as_posix()}"
    if cache_bust is not None:
        url = f"{url}?t={cache_bust}"
    return url


def _serialize_result(result: dict[str, Any]) -> dict[str, Any]:
    """Attach web-friendly media URLs to a LangGraph workflow result."""
    cache_bust = int(time.time() * 1000)

    images = result.get("generated_images") or []
    scenes = result.get("scenes") or []
    audio_path = result.get("generated_audio") or ""
    video_path = result.get("generated_video") or ""
    srt_path = OUTPUT_DIR / "video" / "subtitles.srt"

    image_urls = [
        url for url in (_to_media_url(p, cache_bust) for p in images) if url is not None
    ]

    enriched_scenes: list[dict[str, Any]] = []
    for index, scene in enumerate(scenes):
        scene_copy = dict(scene)
        if index < len(images):
            scene_copy["image_url"] = _to_media_url(images[index], cache_bust)
        enriched_scenes.append(scene_copy)

    return {
        "status": result.get("status", "completed"),
        "error_message": result.get("error_message"),
        "narration_script": result.get("narration_script", ""),
        "hindi_script": result.get("hindi_script", ""),
        "narration_segments": result.get("narration_segments", []),
        "scenes": enriched_scenes,
        "generated_images": image_urls,
        "generated_audio": _to_media_url(audio_path, cache_bust),
        "generated_video": _to_media_url(video_path, cache_bust),
        "subtitles": result.get("subtitles", []),
        "subtitles_srt_url": _to_media_url(srt_path, cache_bust),
    }


def _run_workflow_from_project_root(content: str) -> dict[str, Any]:
    """Execute the LangGraph workflow with cwd set to PROJECT_ROOT."""
    previous_cwd = Path.cwd()
    os.chdir(PROJECT_ROOT)
    try:
        return run_workflow(content)
    finally:
        os.chdir(previous_cwd)


async def health(_request: Request) -> JSONResponse:
    """Health check endpoint."""
    return JSONResponse({"status": "ok", "service": "autogen-studio-backend"})


async def latest_output(_request: Request) -> JSONResponse:
    """Return URLs for the most recently generated output files on disk."""
    cache_bust = int(time.time() * 1000)
    images_dir = OUTPUT_DIR / "images"
    image_files = (
        sorted(images_dir.glob("scene_*.png")) if images_dir.is_dir() else []
    )
    audio_file = OUTPUT_DIR / "audio" / "voiceover_hi.mp3"
    video_file = OUTPUT_DIR / "video" / "final_video.mp4"
    srt_file = OUTPUT_DIR / "video" / "subtitles.srt"

    image_urls = [
        url
        for url in (_to_media_url(img, cache_bust) for img in image_files)
        if url is not None
    ]
    video_url = _to_media_url(video_file, cache_bust)
    audio_url = _to_media_url(audio_file, cache_bust)
    srt_url = _to_media_url(srt_file, cache_bust)

    has_output = bool(video_url or audio_url or image_urls or srt_url)
    return JSONResponse(
        {
            "has_output": has_output,
            "generated_video": video_url,
            "generated_audio": audio_url,
            "generated_images": image_urls,
            "subtitles_srt_url": srt_url,
        }
    )


async def generate(request: Request) -> JSONResponse:
    """Run the LangGraph slideshow pipeline for submitted text."""
    try:
        body = await request.json()
    except Exception:
        return JSONResponse(
            {"error_message": "Invalid JSON request body."},
            status_code=400,
        )

    try:
        payload = GenerateRequest.model_validate(body)
    except ValidationError as exc:
        return JSONResponse(
            {"error_message": "Request must include a 'content' string field.", "details": exc.errors()},
            status_code=422,
        )

    cleaned = " ".join(payload.content.split())
    if not cleaned:
        return JSONResponse(
            {"error_message": "Content cannot be empty. Please paste an article or document."},
            status_code=400,
        )
    if len(cleaned) < MIN_CONTENT_LENGTH:
        return JSONResponse(
            {
                "error_message": (
                    f"Content is too short ({len(cleaned)} chars). "
                    f"Please provide at least {MIN_CONTENT_LENGTH} characters."
                )
            },
            status_code=400,
        )

    result = await run_in_threadpool(_run_workflow_from_project_root, cleaned)
    serialized = _serialize_result(result)

    if serialized["status"] == "failed" or serialized["error_message"]:
        return JSONResponse(serialized, status_code=500)

    return JSONResponse(serialized)


async def serve_media(request: Request) -> FileResponse | JSONResponse:
    """Safely serve generated files from the output/ directory."""
    raw_path = request.path_params.get("file_path", "")
    if not raw_path:
        return JSONResponse({"error_message": "Missing media path."}, status_code=400)

    target = (OUTPUT_DIR / raw_path).resolve()
    try:
        target.relative_to(OUTPUT_DIR)
    except ValueError:
        return JSONResponse({"error_message": "Forbidden path."}, status_code=403)

    if not target.is_file():
        return JSONResponse({"error_message": "File not found."}, status_code=404)

    return FileResponse(target)


cors_origins = [
    origin.strip()
    for origin in os.getenv(
        "CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000",
    ).split(",")
    if origin.strip()
]

routes = [
    Route("/api/health", health, methods=["GET"]),
    Route("/api/latest", latest_output, methods=["GET"]),
    Route("/api/generate", generate, methods=["POST"]),
    Route("/api/media/{file_path:path}", serve_media, methods=["GET"]),
]

middleware = [
    Middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
]

app = Starlette(routes=routes, middleware=middleware)
