import base64
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field
from sarvamai import SarvamAI
from sarvamai.core.api_error import ApiError

from app.workflow.state import GraphState

# Load environment variables from .env into os.environ (override stale shell/session values)
load_dotenv(override=True)

MIN_CONTENT_LENGTH = 50
MIN_SCENES = 3
MAX_SCENES = 6
OUTPUT_DIR = Path("output")
IMAGES_DIR = OUTPUT_DIR / "images"
AUDIO_DIR = OUTPUT_DIR / "audio"
VIDEO_DIR = OUTPUT_DIR / "video"
FINAL_VIDEO_PATH = VIDEO_DIR / "final_video.mp4"
SUBTITLES_SRT_PATH = VIDEO_DIR / "subtitles.srt"
HINDI_FONT_DIR = Path("/usr/share/fonts/truetype/noto")

class Scene(BaseModel):
    """Schema for a single slideshow scene returned by the LLM."""

    scene_number: int = Field(description="Sequential scene number starting at 1.")
    scene_title: str = Field(description="Short 2-5 word title for this slide.")
    description: str = Field(description="Short summary of what happens in this scene.")
    narration_text: str = Field(
        description=(
            "Exact spoken narration sentences for this scene only. "
            "Plain story text without slide numbers, titles, timestamps, or markdown."
        )
    )
    image_prompt: str = Field(
        description="Detailed visual prompt for AI image generation, with no text or watermarks."
    )


class SceneList(BaseModel):
    """Wrapper model so the LLM returns a validated list of scenes."""

    scenes: list[Scene] = Field(
        description="Between 3 and 6 sequential slideshow scenes."
    )


class TranslatedScene(BaseModel):
    """Schema for a single Hindi-translated scene."""

    scene_number: int = Field(description="Matching scene number starting at 1.")
    scene_title: str = Field(description="Short Hindi title for this slide.")
    text: str = Field(
        description=(
            "Natural spoken Hindi (Devanagari) translation of narration_text only. "
            "Preserve original facts and punctuation. No slide numbers, titles, or markdown."
        )
    )


class TranslatedSceneList(BaseModel):
    """Wrapper model so the LLM returns all translated scenes in order."""

    segments: list[TranslatedScene] = Field(
        description="Ordered list of translated narration segments matching the input scenes."
    )


def _fail(message: str) -> dict[str, Any]:
    """Return a standard failure update for GraphState."""
    return {
        "status": "failed",
        "error_message": message,
    }


def _get_llm() -> ChatGroq:
    """Create a LangChain Groq client from environment variables."""
    api_key = (os.getenv("GROQ_API_KEY") or "").strip()
    model = (os.getenv("LLM_MODEL") or "").strip()

    if not api_key or not model:
        raise ValueError("GROQ_API_KEY or LLM_MODEL is missing in .env")

    return ChatGroq(
        api_key=api_key,
        model=model,
        temperature=0.3,
    )


def _strip_editorial_markers(text: str) -> str:
    """Remove accidental slide labels, timestamps, or markdown from spoken text."""
    cleaned = re.sub(r"\[?\d{2}:\d{2}:\d{2}(?:[.,]\d{3})?\s*(?:→|-->|-)\s*\d{2}:\d{2}:\d{2}(?:[.,]\d{3})?\]?", "", text)
    cleaned = re.sub(r"(?im)^\s*(?:\*\*)?(?:स्लाइड|slide)\s*\d+\s*[–\-:|].*$", "", cleaned)
    cleaned = re.sub(r"[*_`#]+", "", cleaned)
    return " ".join(cleaned.split()).strip()


def _split_into_sentences(text: str) -> list[str]:
    """Split Hindi/English narration into complete sentences while keeping punctuation."""
    parts = re.split(r"(?<=[।.?!])\s+", text.strip())
    return [part.strip() for part in parts if part.strip()]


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


def _format_srt_timestamp(seconds: float) -> str:
    """Format seconds into SRT timestamp format HH:MM:SS,mmm."""
    total_ms = max(0, int(round(seconds * 1000)))
    hours = total_ms // 3_600_000
    minutes = (total_ms % 3_600_000) // 60_000
    secs = (total_ms % 60_000) // 1000
    millis = total_ms % 1000
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def _get_ffmpeg_executable() -> str:
    """Return a working FFmpeg executable path from system PATH or imageio-ffmpeg."""
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg

    try:
        import imageio_ffmpeg

        bundled_ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        if bundled_ffmpeg and Path(bundled_ffmpeg).is_file():
            return bundled_ffmpeg
    except Exception:
        pass

    raise FileNotFoundError(
        "FFmpeg executable not found. Install FFmpeg on your system "
        "(e.g., 'sudo apt install ffmpeg') or install the 'imageio-ffmpeg' Python package."
    )


def _probe_media_info(ffmpeg_exe: str, media_path: Path) -> dict[str, Any]:
    """Inspect duration and audio/video streams of a media file using FFmpeg."""
    result = subprocess.run(
        [ffmpeg_exe, "-i", str(media_path)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    stderr = result.stderr or ""
    duration_seconds = 0.0
    match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", stderr)
    if match:
        hours, minutes, secs = match.groups()
        duration_seconds = int(hours) * 3600 + int(minutes) * 60 + float(secs)

    return {
        "duration_seconds": duration_seconds,
        "has_video": "Video:" in stderr,
        "has_audio": "Audio:" in stderr,
    }


def _translate_to_hindi(text: str) -> str:
    """Translate plain narration text into natural, clear spoken Hindi."""
    llm = _get_llm()
    messages = [
        SystemMessage(
            content=(
                "You are a professional Hindi translator. Translate the given "
                "narration script into natural, spoken Hindi (Devanagari script). "
                "Preserve all facts, meaning, and punctuation without adding new information. "
                "Return only the clean spoken Hindi text without headings, slide numbers, or markdown."
            )
        ),
        HumanMessage(content=text),
    ]
    response = llm.invoke(messages)
    return _strip_editorial_markers(str(response.content))


def _write_srt_file(subtitles: list[dict[str, Any]], srt_path: Path) -> None:
    """Write Hindi subtitle segments to an .srt file using their aligned timestamps."""
    lines: list[str] = []

    for index, sub in enumerate(subtitles, start=1):
        start_sec = float(sub.get("start_seconds", 0.0))
        end_sec = float(sub.get("end_seconds", start_sec + 2.0))
        text = str(sub.get("text", "")).strip()
        lines.append(
            f"{index}\n"
            f"{_format_srt_timestamp(start_sec)} --> {_format_srt_timestamp(end_sec)}\n"
            f"{text}\n"
        )

    srt_path.write_text("\n".join(lines), encoding="utf-8")


def _escape_ffmpeg_filter_path(path: Path) -> str:
    """Escape special characters in a file path for FFmpeg filter arguments."""
    return str(path).replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")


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
                    "- Do NOT include slide numbers, scene titles, timestamps, headings, or markdown.\n"
                    "- Return only the clean spoken narration script text."
                )
            ),
            HumanMessage(content=user_content),
        ]
        response = llm.invoke(messages)
        script = _strip_editorial_markers(str(response.content))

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
                    "- Provide a short scene_title (2-5 words) for each slide.\n"
                    "- Provide a short description for each scene.\n"
                    "- Provide narration_text: the exact spoken story sentences for this scene "
                    "(plain text only, NO slide numbers, titles, timestamps, or markdown).\n"
                    "- Together, the scenes' narration_text must cover the whole script in order.\n"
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
            scene_title = _strip_editorial_markers(scene.scene_title) or f"Scene {expected_number}"
            description = scene.description.strip()
            narration_text = _strip_editorial_markers(scene.narration_text)
            image_prompt = scene.image_prompt.strip()
            if not description or not narration_text or not image_prompt:
                return _fail(
                    f"Scene {expected_number} has an empty description, narration_text, or image_prompt."
                )
            validated_scenes.append(
                {
                    "scene_number": scene.scene_number,
                    "scene_title": scene_title,
                    "description": description,
                    "narration_text": narration_text,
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
    # Remove stale scene images from previous runs so fewer-scene runs stay clean
    for old_img in IMAGES_DIR.glob("scene_*.png"):
        old_img.unlink()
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


def translate_to_hindi(state: GraphState) -> dict[str, Any]:
    """Translate each scene's narration and title into Hindi without mixing metadata."""
    scenes = state.get("scenes", [])
    narration_script = state.get("narration_script", "").strip()

    if not scenes and not narration_script:
        return _fail("Cannot translate to Hindi: scenes and narration_script are empty.")

    try:
        # If scenes carry narration_text, translate per-scene so slides stay aligned
        if scenes and all(str(s.get("narration_text", "")).strip() for s in scenes):
            llm = _get_llm()
            structured_llm = llm.with_structured_output(TranslatedSceneList)
            scene_payload = "\n\n".join(
                f"Scene {s['scene_number']} ({s.get('scene_title', '')}): {s['narration_text']}"
                for s in scenes
            )
            messages = [
                SystemMessage(
                    content=(
                        "You are a warm, engaging Hindi storyteller. Translate each scene's "
                        "title into `scene_title` and its narration into `text` in natural, "
                        "conversational spoken Hindi (Devanagari script).\n"
                        "Rules:\n"
                        "- Sound like a human narrator telling a story to an audience, not a stiff textbook.\n"
                        "- Use natural, everyday Hindi phrasing and short, easy-to-follow sentences.\n"
                        "- Use clear punctuation (।, comma, ?, !) for natural speaking pauses.\n"
                        "- Preserve all facts and meaning without inventing information.\n"
                        "- Keep `text` strictly as clean spoken story narration: NO slide numbers, "
                        "NO titles, NO timestamps, NO markdown."
                    )
                ),
                HumanMessage(content=scene_payload),
            ]
            result = structured_llm.invoke(messages)
            if not isinstance(result, TranslatedSceneList) or len(result.segments) != len(scenes):
                return _fail("Hindi translation did not return matching segments for all scenes.")

            segments: list[dict[str, Any]] = []
            for expected_num, seg in enumerate(result.segments, start=1):
                clean_text = _strip_editorial_markers(seg.text)
                if not clean_text:
                    return _fail(f"Hindi translation returned empty text for scene {expected_num}.")
                segments.append(
                    {
                        "scene_number": expected_num,
                        "scene_title": _strip_editorial_markers(seg.scene_title) or f"दृश्य {expected_num}",
                        "text": clean_text,
                        "start_time": 0.0,
                        "end_time": 0.0,
                    }
                )
            hindi_script = " ".join(seg["text"] for seg in segments)
            return {
                "hindi_script": hindi_script,
                "narration_segments": segments,
            }

        # Fallback for simple single-string narration without per-scene text
        hindi_script = _translate_to_hindi(narration_script)
        if not hindi_script:
            return _fail("Hindi translation returned an empty script.")
        return {
            "hindi_script": hindi_script,
            "narration_segments": [
                {
                    "scene_number": 1,
                    "scene_title": "कथा",
                    "text": hindi_script,
                    "start_time": 0.0,
                    "end_time": 0.0,
                }
            ],
        }
    except Exception as exc:
        return _fail(f"Failed to translate narration script to Hindi: {exc}")


def generate_voiceover(state: GraphState) -> dict[str, Any]:
    """Generate Hindi MP3 voiceover per narration segment and measure exact timings."""
    sarvam_api_key = os.getenv("SARVAM_API_KEY", "").strip()
    sarvam_model = os.getenv("SARVAM_MODEL", "").strip()
    sarvam_speaker = os.getenv("SARVAM_SPEAKER", "").strip()

    if not sarvam_api_key or not sarvam_model or not sarvam_speaker:
        return _fail(
            "Missing Sarvam AI configuration. Check SARVAM_API_KEY, "
            "SARVAM_MODEL, and SARVAM_SPEAKER in .env."
        )

    try:
        segments = [dict(seg) for seg in state.get("narration_segments", [])]
        hindi_script = _strip_editorial_markers(state.get("hindi_script", ""))

        if not segments:
            if not hindi_script:
                return _fail(
                    "Cannot generate voiceover: narration_segments and hindi_script are empty."
                )
            segments = [
                {
                    "scene_number": 1,
                    "scene_title": "कथा",
                    "text": hindi_script,
                    "start_time": 0.0,
                    "end_time": 0.0,
                }
            ]

        ffmpeg_exe = _get_ffmpeg_executable()
        client = SarvamAI(api_subscription_key=sarvam_api_key)
        sentence_mp3_paths: list[Path] = []
        current_time = 0.0

        with tempfile.TemporaryDirectory() as tmpdir:
            for seg_index, seg in enumerate(segments, start=1):
                clean_text = _strip_editorial_markers(str(seg.get("text", "")))
                if not clean_text:
                    return _fail(f"Narration segment {seg_index} has empty Hindi text.")
                seg["text"] = clean_text

                sentences = _split_into_sentences(clean_text) or [clean_text]
                seg_start = current_time
                sentence_timings: list[dict[str, Any]] = []

                for sent_idx, sentence in enumerate(sentences, start=1):
                    sub_chunks = _split_text_into_chunks(sentence, max_chars=450)
                    sent_mp3_parts: list[bytes] = []

                    for chunk in sub_chunks:
                        audio_stream = client.text_to_speech.convert_stream(
                            text=chunk,
                            language_code="hi-IN",
                            speaker=sarvam_speaker,
                            model=sarvam_model,
                            pace=0.95,
                            temperature=0.75,
                            enable_preprocessing=True,
                            speech_sample_rate=24000,
                            output_audio_codec="mp3",
                        )
                        chunk_bytes = b"".join(audio_stream)
                        if not chunk_bytes:
                            return _fail("Sarvam AI returned an empty audio stream.")
                        sent_mp3_parts.append(chunk_bytes)

                    sent_bytes = b"".join(sent_mp3_parts)
                    sent_path = Path(tmpdir) / f"seg_{seg_index}_sent_{sent_idx}.mp3"
                    sent_path.write_bytes(sent_bytes)
                    sent_duration = _probe_media_info(ffmpeg_exe, sent_path)["duration_seconds"]
                    if sent_duration <= 0:
                        return _fail(
                            f"Could not measure audio duration for scene {seg_index}, sentence {sent_idx}."
                        )

                    sent_start = round(current_time, 3)
                    current_time += sent_duration
                    sent_end = round(current_time, 3)
                    sentence_timings.append(
                        {
                            "text": sentence,
                            "start_time": sent_start,
                            "end_time": sent_end,
                        }
                    )
                    sentence_mp3_paths.append(sent_path)

                seg["start_time"] = round(seg_start, 3)
                seg["end_time"] = round(current_time, 3)
                seg["sentence_timings"] = sentence_timings

            AUDIO_DIR.mkdir(parents=True, exist_ok=True)
            audio_path = AUDIO_DIR / "voiceover_hi.mp3"
            if audio_path.is_file():
                audio_path.unlink()

            # Combine sentence MP3s via FFmpeg concat demuxer so the final file
            # is a single clean MP3 stream without raw-concatenation header glitches.
            concat_audio_file = Path(tmpdir) / "concat_audio.txt"
            concat_audio_lines = [
                f"file '{str(p.resolve()).replace(chr(39), chr(39) + chr(92) + chr(39) + chr(39))}'"
                for p in sentence_mp3_paths
            ]
            concat_audio_file.write_text("\n".join(concat_audio_lines) + "\n", encoding="utf-8")
            proc = subprocess.run(
                [
                    ffmpeg_exe,
                    "-y",
                    "-f",
                    "concat",
                    "-safe",
                    "0",
                    "-i",
                    str(concat_audio_file),
                    "-c:a",
                    "libmp3lame",
                    "-ar",
                    "24000",
                    "-b:a",
                    "128k",
                    str(audio_path.resolve()),
                ],
                capture_output=True,
                text=True,
                timeout=120,
            )
            if proc.returncode != 0:
                return _fail(f"FFmpeg failed while combining audio chunks: {proc.stderr[-400:]}")

        final_audio_info = _probe_media_info(ffmpeg_exe, audio_path)
        final_duration = final_audio_info["duration_seconds"]
        if not final_audio_info["has_audio"] or final_duration <= 0:
            return _fail("Combined voiceover MP3 is missing a valid audio stream.")

        # Normalize segment/sentence timings to match the exact combined MP3 duration
        if current_time > 0 and abs(final_duration - current_time) > 0.01:
            scale = final_duration / current_time
            for seg in segments:
                seg["start_time"] = round(seg["start_time"] * scale, 3)
                seg["end_time"] = round(seg["end_time"] * scale, 3)
                for st_item in seg.get("sentence_timings", []):
                    st_item["start_time"] = round(st_item["start_time"] * scale, 3)
                    st_item["end_time"] = round(st_item["end_time"] * scale, 3)

        clean_hindi_script = " ".join(seg["text"] for seg in segments)

        return {
            "hindi_script": clean_hindi_script,
            "narration_segments": segments,
            "generated_audio": str(audio_path),
        }
    except ApiError as exc:
        return _fail(f"Sarvam AI API error (status {exc.status_code}): {exc.body}")
    except Exception as exc:
        return _fail(f"Failed to generate Hindi voiceover via Sarvam AI: {exc}")


def generate_subtitles(state: GraphState) -> dict[str, Any]:
    """Generate audio-aligned Hindi subtitles from narration_segments (exact spoken text)."""
    segments = state.get("narration_segments", [])
    hindi_script = state.get("hindi_script", "").strip()

    if not segments and not hindi_script:
        return _fail("Cannot generate subtitles: narration_segments and hindi_script are empty.")

    try:
        if not segments:
            segments = [
                {
                    "scene_number": 1,
                    "scene_title": "कथा",
                    "text": hindi_script,
                    "start_time": 0.0,
                    "end_time": max(4.0, len(hindi_script) / 15.0),
                }
            ]

        subtitles: list[dict[str, Any]] = []
        sub_index = 1

        for seg in segments:
            sentence_timings = seg.get("sentence_timings") or [
                {
                    "text": str(seg.get("text", "")).strip(),
                    "start_time": float(seg.get("start_time", 0.0)),
                    "end_time": float(seg.get("end_time", 4.0)),
                }
            ]

            for sent in sentence_timings:
                sent_text = str(sent.get("text", "")).strip()
                if not sent_text:
                    continue
                sent_start = float(sent.get("start_time", 0.0))
                sent_end = float(sent.get("end_time", sent_start + 3.0))
                sent_duration = max(0.5, sent_end - sent_start)

                # Each sentence has measured Sarvam MP3 start/end timestamps.
                # Long sentences (>80 chars) are split into readable lines with
                # character-proportional timing inside that single sentence's window.
                lines = _split_text_into_chunks(sent_text, max_chars=80)
                total_chars = sum(len(line) for line in lines) or 1
                cursor = sent_start

                for line_idx, line_text in enumerate(lines):
                    if line_idx == len(lines) - 1:
                        line_end = sent_end
                    else:
                        line_end = cursor + sent_duration * (len(line_text) / total_chars)

                    subtitles.append(
                        {
                            "index": sub_index,
                            "scene_number": seg.get("scene_number", 1),
                            "scene_title": seg.get("scene_title", ""),
                            "start_time": _format_timestamp(cursor),
                            "end_time": _format_timestamp(line_end),
                            "start_seconds": round(cursor, 3),
                            "end_seconds": round(line_end, 3),
                            "text": line_text,
                        }
                    )
                    sub_index += 1
                    cursor = line_end

        if not subtitles:
            return _fail("Failed to build subtitle segments from Hindi narration.")

        # Validate strictly chronological, non-overlapping subtitle timestamps
        prev_end = 0.0
        for sub in subtitles:
            if sub["end_seconds"] <= sub["start_seconds"] or sub["start_seconds"] < prev_end - 0.005:
                return _fail(
                    f"Invalid or overlapping subtitle timing at index {sub['index']}: "
                    f"{sub['start_seconds']} -> {sub['end_seconds']}."
                )
            prev_end = sub["end_seconds"]

        return {"subtitles": subtitles}
    except Exception as exc:
        return _fail(f"Failed to generate Hindi subtitles: {exc}")


def assemble_video(state: GraphState) -> dict[str, Any]:
    """Combine generated images, Hindi voiceover, and subtitles into final_video.mp4."""
    try:
        ffmpeg_exe = _get_ffmpeg_executable()
    except FileNotFoundError as exc:
        return _fail(str(exc))

    images = state.get("generated_images", [])
    audio_path_str = state.get("generated_audio", "")
    subtitles = state.get("subtitles", [])

    if not images:
        return _fail("Cannot assemble video: no generated images found.")
    missing_images = [img for img in images if not Path(img).is_file()]
    if missing_images:
        return _fail(
            f"Cannot assemble video: missing image file(s): {', '.join(missing_images)}."
        )

    audio_path = Path(audio_path_str) if audio_path_str else None
    if not audio_path or not audio_path.is_file():
        return _fail(f"Cannot assemble video: audio file not found at '{audio_path_str}'.")

    if not subtitles:
        return _fail("Cannot assemble video: no subtitles found.")

    try:
        audio_info = _probe_media_info(ffmpeg_exe, audio_path)
        audio_duration = audio_info["duration_seconds"]
        if not audio_info["has_audio"] or audio_duration <= 0:
            return _fail(
                f"Cannot assemble video: '{audio_path}' does not contain a valid audio stream."
            )

        VIDEO_DIR.mkdir(parents=True, exist_ok=True)
        for stale_file in (SUBTITLES_SRT_PATH, FINAL_VIDEO_PATH):
            if stale_file.is_file():
                stale_file.unlink()
        _write_srt_file(subtitles, SUBTITLES_SRT_PATH)

        if not SUBTITLES_SRT_PATH.is_file() or SUBTITLES_SRT_PATH.stat().st_size == 0:
            return _fail("Failed to write subtitles.srt.")

        segments = state.get("narration_segments", [])
        if len(segments) == len(images):
            image_durations = [
                max(0.5, float(seg["end_time"]) - float(seg["start_time"]))
                for seg in segments
            ]
        else:
            equal_duration = audio_duration / len(images)
            image_durations = [equal_duration] * len(images)

        srt_escaped = _escape_ffmpeg_filter_path(SUBTITLES_SRT_PATH.resolve())
        font_dir_part = (
            f":fontsdir='{_escape_ffmpeg_filter_path(HINDI_FONT_DIR)}'"
            if HINDI_FONT_DIR.is_dir()
            else ""
        )
        subtitle_style = (
            "FontName=Noto Sans Devanagari,FontSize=20,"
            "PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,"
            "BorderStyle=1,Outline=2,Shadow=1,Alignment=2,MarginV=28"
        )
        # Generate 25 fps BEFORE the subtitles filter so FFmpeg evaluates
        # SRT timestamps on every video frame, not just once per slide image.
        video_filter = (
            "fps=25,"
            "scale=1280:720:force_original_aspect_ratio=decrease,"
            "pad=1280:720:(ow-iw)/2:(oh-ih)/2:black,"
            "setsar=1,"
            f"subtitles='{srt_escaped}'{font_dir_part}:force_style='{subtitle_style}'"
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            concat_file = Path(tmpdir) / "concat_images.txt"
            concat_lines: list[str] = []
            for img, img_duration in zip(images, image_durations):
                abs_img = str(Path(img).resolve()).replace("'", "'\\''")
                concat_lines.append(f"file '{abs_img}'")
                concat_lines.append(f"duration {img_duration:.6f}")
            # FFmpeg concat demuxer requires repeating the final file without duration
            last_img = str(Path(images[-1]).resolve()).replace("'", "'\\''")
            concat_lines.append(f"file '{last_img}'")
            concat_file.write_text("\n".join(concat_lines) + "\n", encoding="utf-8")

            cmd = [
                ffmpeg_exe,
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_file),
                "-i",
                str(audio_path.resolve()),
                "-vf",
                video_filter,
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-ar",
                "44100",
                "-t",
                f"{audio_duration:.3f}",
                "-movflags",
                "+faststart",
                str(FINAL_VIDEO_PATH.resolve()),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            if proc.returncode != 0:
                return _fail(f"FFmpeg failed while assembling video: {proc.stderr[-500:]}")

        if not FINAL_VIDEO_PATH.is_file() or FINAL_VIDEO_PATH.stat().st_size == 0:
            return _fail(f"Final MP4 video was not created at '{FINAL_VIDEO_PATH}'.")

        video_info = _probe_media_info(ffmpeg_exe, FINAL_VIDEO_PATH)
        if not video_info["has_video"] or not video_info["has_audio"]:
            return _fail(
                f"Final MP4 '{FINAL_VIDEO_PATH}' must contain both video and audio streams "
                f"(has_video={video_info['has_video']}, has_audio={video_info['has_audio']})."
            )
        if abs(video_info["duration_seconds"] - audio_duration) > 1.5:
            return _fail(
                f"Final MP4 duration ({video_info['duration_seconds']:.2f}s) does not match "
                f"audio duration ({audio_duration:.2f}s)."
            )

        return {
            "generated_video": str(FINAL_VIDEO_PATH),
            "status": "completed",
            "error_message": None,
        }
    except subprocess.TimeoutExpired:
        return _fail("FFmpeg timed out while assembling the final MP4 video.")
    except Exception as exc:
        return _fail(f"Failed to assemble video: {exc}")
