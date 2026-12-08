"""LangGraph node functions for the AutoGen-Studio slideshow workflow.

Each function in this file is a LangGraph "node":
- It takes the current `GraphState` as input.
- It performs one focused step of the pipeline.
- It returns a dictionary containing only the state fields it updated.
"""

import base64
import os
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field
from sarvamai import SarvamAI
from sarvamai.core.api_error import ApiError

from app.workflow.state import GraphState

# Load environment variables from .env into os.environ
load_dotenv()

MIN_CONTENT_LENGTH = 50
MIN_SCENES = 3
MAX_SCENES = 6
OUTPUT_DIR = Path("output")
IMAGES_DIR = OUTPUT_DIR / "images"
AUDIO_DIR = OUTPUT_DIR / "audio"


# ---------------------------------------------------------------------------
# Pydantic Models for Structured Scene Output
# ---------------------------------------------------------------------------


class Scene(BaseModel):
    """Schema for a single slideshow scene returned by Gemini."""

    scene_number: int = Field(description="Sequential scene number starting at 1.")
    description: str = Field(description="Short summary of what happens in this scene.")
    image_prompt: str = Field(
        description="Detailed visual prompt for AI image generation, with no text or watermarks."
    )


class SceneList(BaseModel):
    """Wrapper model so Gemini returns a validated list of scenes."""

    scenes: list[Scene] = Field(
        description="Between 3 and 6 sequential slideshow scenes."
    )


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------


def _fail(message: str) -> dict[str, Any]:
    """Return a standard failure update for GraphState."""
    return {
        "status": "failed",
        "error_message": message,
    }


def _get_llm() -> ChatGoogleGenerativeAI:
    """Create a LangChain Gemini client from environment variables."""
    api_key = os.getenv("GEMINI_API_KEY")
    model = os.getenv("LLM_MODEL", "gemini-2.5-flash")

    if not api_key:
        raise ValueError("GEMINI_API_KEY is missing in .env")

    return ChatGoogleGenerativeAI(
        google_api_key=api_key,
        model=model,
        temperature=0.3,
    )


def _translate_to_hindi(text: str) -> str:
    """Translate the narration script into natural, clear Hindi."""
    llm = _get_llm()
    messages = [
        SystemMessage(
            content=(
                "You are a professional Hindi translator. Translate the given "
                "narration script into natural, spoken Hindi (Devanagari script). "
                "Preserve all facts and meaning accurately without adding new information. "
                "Return only the Hindi text."
            )
        ),
        HumanMessage(content=text),
    ]
    response = llm.invoke(messages)
    return str(response.content).strip()


def _split_text_into_chunks(text: str, max_chars: int = 450) -> list[str]:
    """Split text into chunks within max_chars without breaking words."""
    words = text.split()
    chunks: list[str] = []
    current = ""

    for word in words:
        candidate = f"{current} {word}".strip() if current else word
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = word

    if current:
        chunks.append(current)

    return chunks


def _format_timestamp(seconds: float) -> str:
    """Format seconds into HH:MM:SS."""
    total_seconds = int(seconds)
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    secs = total_seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


# ---------------------------------------------------------------------------
# LangGraph Workflow Nodes
# ---------------------------------------------------------------------------


def receive_content(state: GraphState) -> dict[str, Any]:
    """Validate user-provided text before running the AI pipeline.

    Removes extra whitespace, checks that content is not empty, and verifies
    it meets the minimum character length. Does not fetch URLs or scrape web pages.
    """
    raw_content = state.get("user_content", "")
    if not isinstance(raw_content, str):
        return _fail("User content must be plain text.")

    # Collapse extra spaces, tabs, and blank lines into single spaces
    cleaned_content = " ".join(raw_content.split())

    if not cleaned_content:
        return _fail("User content cannot be empty. Please provide article or document text.")

    if len(cleaned_content) < MIN_CONTENT_LENGTH:
        return _fail(
            f"User content is too short ({len(cleaned_content)} chars). "
            f"Please provide at least {MIN_CONTENT_LENGTH} characters."
        )

    return {
        "user_content": cleaned_content,
        "status": "in_progress",
        "error_message": None,
    }


def prepare_content(state: GraphState) -> dict[str, Any]:
    """Convert the user's text into a clear, fact-preserving narration script."""
    user_content = state.get("user_content", "").strip()
    if not user_content:
        return _fail("Cannot prepare narration script: user_content is empty.")

    try:
        llm = _get_llm()
        messages = [
            SystemMessage(
                content=(
                    "You are an expert slideshow scriptwriter. Convert the user's "
                    "article or document into a concise, engaging narration script "
                    "suitable for a slideshow presentation.\n"
                    "Rules:\n"
                    "- Preserve all important facts and core meaning.\n"
                    "- Do NOT invent facts, statistics, or claims not present in the source.\n"
                    "- Write in clear, natural spoken sentences.\n"
                    "- Return only the narration script text."
                )
            ),
            HumanMessage(content=user_content),
        ]
        response = llm.invoke(messages)
        script = str(response.content).strip()

        if not script:
            return _fail("LLM returned an empty narration script.")

        return {"narration_script": script}
    except Exception as exc:
        return _fail(f"Failed to prepare narration script: {exc}")


def generate_scenes(state: GraphState) -> dict[str, Any]:
    """Break the narration script into 3 to 6 logical scenes using structured output."""
    narration_script = state.get("narration_script", "").strip()
    if not narration_script:
        return _fail("Cannot generate scenes: narration_script is empty.")

    try:
        llm = _get_llm()
        structured_llm = llm.with_structured_output(SceneList)
        messages = [
            SystemMessage(
                content=(
                    "You are a visual director. Divide the given narration script into "
                    "3 to 6 logical slideshow scenes.\n"
                    "Rules:\n"
                    "- Number scenes sequentially starting at 1.\n"
                    "- Provide a short description for each scene.\n"
                    "- Provide a detailed visual image_prompt for an AI image generator "
                    "(no text or watermarks in the image)."
                )
            ),
            HumanMessage(content=narration_script),
        ]
        result = structured_llm.invoke(messages)

        if not isinstance(result, SceneList) or not result.scenes:
            return _fail("Failed to generate scenes: LLM returned an empty scene list.")

        scenes = result.scenes
        if not (MIN_SCENES <= len(scenes) <= MAX_SCENES):
            return _fail(
                f"Expected between {MIN_SCENES} and {MAX_SCENES} scenes, "
                f"but got {len(scenes)}."
            )

        validated_scenes: list[dict[str, Any]] = []
        for expected_number, scene in enumerate(scenes, start=1):
            if scene.scene_number != expected_number:
                return _fail(
                    f"Scene numbers must be sequential starting at 1 "
                    f"(expected {expected_number}, got {scene.scene_number})."
                )
            description = scene.description.strip()
            image_prompt = scene.image_prompt.strip()
            if not description or not image_prompt:
                return _fail(
                    f"Scene {expected_number} has an empty description or image_prompt."
                )
            validated_scenes.append(
                {
                    "scene_number": scene.scene_number,
                    "description": description,
                    "image_prompt": image_prompt,
                }
            )

        return {"scenes": validated_scenes}
    except Exception as exc:
        return _fail(f"Failed to generate scenes: {exc}")


def generate_images(state: GraphState) -> dict[str, Any]:
    """Generate an AI image for each scene using Cloudflare Workers AI."""
    account_id = os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip()
    api_token = os.getenv("CLOUDFLARE_API_TOKEN", "").strip()
    model = os.getenv("CLOUDFLARE_IMAGE_MODEL", "").strip()

    if not account_id or not api_token or not model:
        return _fail(
            "Missing Cloudflare configuration. Check CLOUDFLARE_ACCOUNT_ID, "
            "CLOUDFLARE_API_TOKEN, and CLOUDFLARE_IMAGE_MODEL in .env."
        )

    scenes = state.get("scenes", [])
    if not scenes:
        return _fail("Cannot generate images: no scenes found.")

    endpoint = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{model}"
    headers = {"Authorization": f"Bearer {api_token}"}

    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    image_paths: list[str] = []

    try:
        for index, scene in enumerate(scenes, start=1):
            prompt = str(scene.get("image_prompt", "")).strip()
            if not prompt:
                return _fail(f"Scene {index} is missing an image_prompt.")

            response = requests.post(
                endpoint,
                headers=headers,
                json={"prompt": prompt},
                timeout=60,
            )
            response.raise_for_status()

            content_type = response.headers.get("Content-Type", "")
            if "application/json" in content_type:
                payload = response.json()
                image_b64 = payload.get("result", {}).get("image")
                if not image_b64:
                    return _fail(f"Cloudflare API did not return image data for scene {index}.")
                image_bytes = base64.b64decode(image_b64)
            else:
                image_bytes = response.content

            if not image_bytes:
                return _fail(f"Cloudflare API returned empty image bytes for scene {index}.")

            image_path = IMAGES_DIR / f"scene_{index}.png"
            image_path.write_bytes(image_bytes)
            image_paths.append(str(image_path))

        return {"generated_images": image_paths}
    except requests.exceptions.Timeout:
        return _fail("Cloudflare Workers AI request timed out while generating images.")
    except requests.exceptions.RequestException as exc:
        return _fail(f"Cloudflare Workers AI request failed: {exc}")
    except Exception as exc:
        return _fail(f"Failed to generate images: {exc}")


def generate_voiceover(state: GraphState) -> dict[str, Any]:
    """Generate Hindi voiceover MP3 audio using the official Sarvam AI SDK."""
    sarvam_api_key = os.getenv("SARVAM_API_KEY", "").strip()
    sarvam_model = os.getenv("SARVAM_MODEL", "").strip()
    sarvam_speaker = os.getenv("SARVAM_SPEAKER", "").strip()

    if not sarvam_api_key or not sarvam_model or not sarvam_speaker:
        return _fail(
            "Missing Sarvam AI configuration. Check SARVAM_API_KEY, "
            "SARVAM_MODEL, and SARVAM_SPEAKER in .env."
        )

    try:
        # Reuse hindi_script if already present; otherwise translate narration_script.
        hindi_script = state.get("hindi_script", "").strip()
        if not hindi_script:
            narration_script = state.get("narration_script", "").strip()
            if not narration_script:
                return _fail(
                    "Cannot generate voiceover: both hindi_script and narration_script are empty."
                )
            hindi_script = _translate_to_hindi(narration_script)
            if not hindi_script:
                return _fail("Hindi translation returned an empty script.")

        chunks = _split_text_into_chunks(hindi_script, max_chars=450)
        if not chunks:
            return _fail("Could not split Hindi script into audio chunks.")

        client = SarvamAI(api_subscription_key=sarvam_api_key)
        mp3_chunks: list[bytes] = []

        for chunk in chunks:
            # convert_stream returns an Iterator[bytes] of MP3 audio chunks
            audio_stream = client.text_to_speech.convert_stream(
                text=chunk,
                language_code="hi-IN",
                speaker=sarvam_speaker,
                model=sarvam_model,
                pace=1,
                speech_sample_rate=24000,
                output_audio_codec="mp3",
            )
            chunk_bytes = b"".join(audio_stream)
            if not chunk_bytes:
                return _fail("Sarvam AI returned an empty audio stream.")
            mp3_chunks.append(chunk_bytes)

        AUDIO_DIR.mkdir(parents=True, exist_ok=True)
        audio_path = AUDIO_DIR / "voiceover_hi.mp3"
        audio_path.write_bytes(b"".join(mp3_chunks))

        return {
            "hindi_script": hindi_script,
            "generated_audio": str(audio_path),
        }
    except ApiError as exc:
        return _fail(f"Sarvam AI API error (status {exc.status_code}): {exc.body}")
    except Exception as exc:
        return _fail(f"Failed to generate Hindi voiceover via Sarvam AI: {exc}")


def generate_subtitles(state: GraphState) -> dict[str, Any]:
    """Generate segmented Hindi subtitles by reusing state['hindi_script']."""
    hindi_script = state.get("hindi_script", "").strip()
    if not hindi_script:
        return _fail("Cannot generate subtitles: hindi_script is empty.")

    try:
        segments = _split_text_into_chunks(hindi_script, max_chars=80)
        if not segments:
            return _fail("Failed to split hindi_script into subtitle segments.")

        subtitles: list[dict[str, Any]] = []
        current_time = 0.0
        # Note: These are fixed estimated timestamps (4s per segment) for slideshow
        # display, NOT synchronized to exact word-level audio timings.
        seconds_per_segment = 4.0

        for index, text in enumerate(segments, start=1):
            start_time = _format_timestamp(current_time)
            end_time = _format_timestamp(current_time + seconds_per_segment)
            subtitles.append(
                {
                    "index": index,
                    "start_time": start_time,
                    "end_time": end_time,
                    "text": text,
                }
            )
            current_time += seconds_per_segment

        return {"subtitles": subtitles}
    except Exception as exc:
        return _fail(f"Failed to generate Hindi subtitles: {exc}")


def finalize_output(state: GraphState) -> dict[str, Any]:
    """Verify all generated slideshow files exist on disk and mark workflow completed."""
    images = state.get("generated_images", [])
    audio = state.get("generated_audio", "")
    subtitles = state.get("subtitles", [])

    if not images:
        return _fail("Cannot finalize output: no generated images found.")

    missing_images = [img for img in images if not Path(img).is_file()]
    if missing_images:
        return _fail(
            f"Cannot finalize output: missing image file(s): {', '.join(missing_images)}."
        )

    if not audio or not Path(audio).is_file():
        return _fail(f"Cannot finalize output: audio file not found at '{audio}'.")

    if not subtitles:
        return _fail("Cannot finalize output: no subtitles found.")

    return {
        "generated_images": images,
        "generated_audio": audio,
        "subtitles": subtitles,
        "status": "completed",
        "error_message": None,
    }
