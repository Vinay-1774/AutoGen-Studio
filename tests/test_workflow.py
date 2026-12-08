"""Simple unit tests for the AutoGen-Studio LangGraph workflow.

All external APIs (Groq, Cloudflare Workers AI, Sarvam AI) are mocked so
these tests run fast and do not consume API credits.
"""

import base64
import io
import os
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import MagicMock, patch

from app.workflow import graph, nodes


def _make_dummy_wav_bytes() -> bytes:
    """Create a tiny valid WAV payload in memory for mocking Sarvam AI."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(16000)
        wav_file.writeframes(b"\x00\x00" * 160)
    return buffer.getvalue()


def _base_state(user_content: str = "") -> dict:
    """Return a clean initial GraphState dictionary for tests."""
    return {
        "user_content": user_content,
        "narration_script": "",
        "hindi_script": "",
        "scenes": [],
        "generated_images": [],
        "generated_audio": "",
        "subtitles": [],
        "generated_video": "",
        "status": "pending",
        "error_message": None,
    }


class TestWorkflowNodes(unittest.TestCase):
    """Tests for individual LangGraph nodes and end-to-end execution."""

    def test_01_empty_content(self) -> None:
        """receive_content fails cleanly on empty or whitespace-only input."""
        result = nodes.receive_content(_base_state("   \n\t  "))
        self.assertEqual(result["status"], "failed")
        self.assertIn("empty", result["error_message"].lower())

    def test_02_valid_content(self) -> None:
        """receive_content normalizes whitespace and accepts valid text."""
        raw = "  Artificial intelligence   is transforming\n\nmodern education and healthcare worldwide.  "
        result = nodes.receive_content(_base_state(raw))
        self.assertEqual(result["status"], "in_progress")
        self.assertIsNone(result["error_message"])
        self.assertNotIn("\n", result["user_content"])

    @patch("app.workflow.nodes._get_llm")
    def test_03_narration_generation(self, mock_get_llm: MagicMock) -> None:
        """prepare_content returns a clean narration script from the mocked LLM."""
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = MagicMock(content="AI is transforming education and healthcare.")
        mock_get_llm.return_value = mock_llm

        state = _base_state("Artificial intelligence is transforming modern education and healthcare worldwide.")
        result = nodes.prepare_content(state)
        self.assertEqual(result["narration_script"], "AI is transforming education and healthcare.")

    @patch("app.workflow.nodes._get_llm")
    def test_04_scene_generation(self, mock_get_llm: MagicMock) -> None:
        """generate_scenes parses structured Pydantic SceneList output."""
        scene_list = nodes.SceneList(
            scenes=[
                nodes.Scene(scene_number=1, description="Intro", image_prompt="Classroom with tablets"),
                nodes.Scene(scene_number=2, description="Healthcare", image_prompt="Doctor using AI screen"),
                nodes.Scene(scene_number=3, description="Future", image_prompt="Futuristic smart city"),
            ]
        )
        mock_structured = MagicMock()
        mock_structured.invoke.return_value = scene_list
        mock_llm = MagicMock()
        mock_llm.with_structured_output.return_value = mock_structured
        mock_get_llm.return_value = mock_llm

        state = _base_state()
        state["narration_script"] = "AI is changing classrooms and hospitals."
        result = nodes.generate_scenes(state)

        self.assertEqual(len(result["scenes"]), 3)
        self.assertEqual(result["scenes"][0]["scene_number"], 1)

    @patch("app.workflow.nodes._get_llm")
    def test_05_invalid_scene_response(self, mock_get_llm: MagicMock) -> None:
        """generate_scenes fails if scene count is below 3 or numbers are non-sequential."""
        bad_scenes = nodes.SceneList(
            scenes=[
                nodes.Scene(scene_number=1, description="Only one", image_prompt="One image"),
            ]
        )
        mock_structured = MagicMock()
        mock_structured.invoke.return_value = bad_scenes
        mock_llm = MagicMock()
        mock_llm.with_structured_output.return_value = mock_structured
        mock_get_llm.return_value = mock_llm

        state = _base_state()
        state["narration_script"] = "Short narration."
        result = nodes.generate_scenes(state)

        self.assertEqual(result["status"], "failed")
        self.assertIn("3 and 6", result["error_message"])

    @patch("app.workflow.nodes.requests.post")
    def test_06_image_generation_mock(self, mock_post: MagicMock) -> None:
        """generate_images saves mocked Cloudflare image bytes to output/images."""
        mock_resp = MagicMock()
        mock_resp.headers = {"Content-Type": "application/json"}
        mock_resp.json.return_value = {
            "result": {"image": base64.b64encode(b"fake-png-bytes").decode("utf-8")}
        }
        mock_post.return_value = mock_resp

        with tempfile.TemporaryDirectory() as tmpdir:
            with patch("app.workflow.nodes.IMAGES_DIR", Path(tmpdir)), patch.dict(
                os.environ,
                {
                    "CLOUDFLARE_ACCOUNT_ID": "acc-123",
                    "CLOUDFLARE_API_TOKEN": "tok-123",
                    "CLOUDFLARE_IMAGE_MODEL": "@cf/black-forest-labs/flux-1-schnell",
                },
            ):
                state = _base_state()
                state["scenes"] = [
                    {"scene_number": 1, "description": "S1", "image_prompt": "A sunny park"},
                    {"scene_number": 2, "description": "S2", "image_prompt": "A modern library"},
                ]
                result = nodes.generate_images(state)

                self.assertEqual(len(result["generated_images"]), 2)
                for img_path in result["generated_images"]:
                    self.assertTrue(Path(img_path).is_file())

    @patch("app.workflow.nodes.SarvamAI")
    @patch("app.workflow.nodes._translate_to_hindi")
    def test_07_hindi_voiceover_mock(
        self, mock_translate: MagicMock, mock_sarvam_cls: MagicMock
    ) -> None:
        """generate_voiceover stores hindi_script and saves mocked Sarvam MP3 audio."""
        mock_translate.return_value = "यह एक परीक्षण हिंदी स्क्रिप्ट है।"
        mock_client = MagicMock()
        mock_client.text_to_speech.convert_stream.return_value = iter(
            [b"fake-mp3-chunk-1", b"fake-mp3-chunk-2"]
        )
        mock_sarvam_cls.return_value = mock_client

        with tempfile.TemporaryDirectory() as tmpdir:
            with patch("app.workflow.nodes.AUDIO_DIR", Path(tmpdir)), patch.dict(
                os.environ,
                {
                    "SARVAM_API_KEY": "sarvam-key",
                    "SARVAM_MODEL": "bulbul:v4-flash",
                    "SARVAM_SPEAKER": "shubh_enhi_ads",
                },
            ):
                state = _base_state()
                state["narration_script"] = "This is a test script."
                result = nodes.generate_voiceover(state)

                self.assertEqual(result["hindi_script"], "यह एक परीक्षण हिंदी स्क्रिप्ट है।")
                self.assertTrue(result["generated_audio"].endswith("voiceover_hi.mp3"))
                self.assertTrue(Path(result["generated_audio"]).is_file())
                self.assertEqual(
                    Path(result["generated_audio"]).read_bytes(),
                    b"fake-mp3-chunk-1fake-mp3-chunk-2",
                )

    @patch("app.workflow.nodes._translate_to_hindi")
    def test_08_subtitles_reuse_hindi_script(self, mock_translate: MagicMock) -> None:
        """generate_subtitles reuses state['hindi_script'] without calling translation again."""
        state = _base_state()
        state["hindi_script"] = "पहला वाक्य यहाँ है। दूसरा वाक्य यहाँ है।"
        result = nodes.generate_subtitles(state)

        mock_translate.assert_not_called()
        self.assertGreaterEqual(len(result["subtitles"]), 1)
        self.assertEqual(result["subtitles"][0]["index"], 1)
        self.assertIn("start_time", result["subtitles"][0])
        self.assertIn("end_time", result["subtitles"][0])

    @patch("app.workflow.nodes._probe_media_info")
    @patch("app.workflow.nodes._get_ffmpeg_executable", return_value="ffmpeg")
    def test_09_finalize_output_validation(
        self, _mock_ffmpeg: MagicMock, mock_probe: MagicMock
    ) -> None:
        """finalize_output verifies files and media streams exist before marking completed."""
        # Missing files should fail
        missing_state = _base_state()
        missing_state["generated_images"] = ["/nonexistent/scene_1.png"]
        missing_state["generated_audio"] = "/nonexistent/voiceover_hi.mp3"
        missing_state["subtitles"] = [
            {"index": 1, "start_time": "00:00:00", "end_time": "00:00:04", "text": "Hi"}
        ]
        missing_state["generated_video"] = "/nonexistent/final_video.mp4"
        failed = nodes.finalize_output(missing_state)
        self.assertEqual(failed["status"], "failed")

        # Existing files with valid streams should succeed
        mock_probe.side_effect = [
            {"duration_seconds": 4.0, "has_video": False, "has_audio": True},
            {"duration_seconds": 4.0, "has_video": True, "has_audio": True},
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            img = Path(tmpdir) / "scene_1.png"
            aud = Path(tmpdir) / "voiceover_hi.mp3"
            vid = Path(tmpdir) / "final_video.mp4"
            srt = Path(tmpdir) / "subtitles.srt"
            img.write_bytes(b"png")
            aud.write_bytes(b"mp3")
            vid.write_bytes(b"mp4")
            srt.write_text("1\n00:00:00,000 --> 00:00:04,000\nHi\n", encoding="utf-8")

            with patch("app.workflow.nodes.SUBTITLES_SRT_PATH", srt):
                valid_state = _base_state()
                valid_state["generated_images"] = [str(img)]
                valid_state["generated_audio"] = str(aud)
                valid_state["subtitles"] = missing_state["subtitles"]
                valid_state["generated_video"] = str(vid)
                completed = nodes.finalize_output(valid_state)
                self.assertEqual(completed["status"], "completed")
                self.assertIsNone(completed["error_message"])

    @patch("app.workflow.nodes._probe_media_info")
    @patch("app.workflow.nodes.subprocess.run")
    @patch("app.workflow.nodes._get_ffmpeg_executable", return_value="ffmpeg")
    @patch("app.workflow.nodes.SarvamAI")
    @patch("app.workflow.nodes.requests.post")
    @patch("app.workflow.nodes._get_llm")
    def test_10_complete_workflow_execution(
        self,
        mock_get_llm: MagicMock,
        mock_post: MagicMock,
        mock_sarvam_cls: MagicMock,
        _mock_ffmpeg: MagicMock,
        mock_subprocess_run: MagicMock,
        mock_probe: MagicMock,
    ) -> None:
        """run_workflow executes all 9 nodes end-to-end with mocked APIs and FFmpeg."""
        scene_list = nodes.SceneList(
            scenes=[
                nodes.Scene(scene_number=1, description="S1", image_prompt="Prompt 1"),
                nodes.Scene(scene_number=2, description="S2", image_prompt="Prompt 2"),
                nodes.Scene(scene_number=3, description="S3", image_prompt="Prompt 3"),
            ]
        )
        mock_structured = MagicMock()
        mock_structured.invoke.return_value = scene_list

        mock_llm = MagicMock()
        mock_llm.invoke.side_effect = [
            MagicMock(content="Clean narration script."),
            MagicMock(content="साफ़ हिंदी स्क्रिप्ट।"),
        ]
        mock_llm.with_structured_output.return_value = mock_structured
        mock_get_llm.return_value = mock_llm

        img_resp = MagicMock(
            headers={"Content-Type": "application/json"},
        )
        img_resp.json.return_value = {
            "result": {"image": base64.b64encode(b"img-bytes").decode("utf-8")}
        }
        mock_post.side_effect = [img_resp, img_resp, img_resp]

        mock_sarvam = MagicMock()
        mock_sarvam.text_to_speech.convert_stream.return_value = iter([b"mp3-bytes"])
        mock_sarvam_cls.return_value = mock_sarvam

        mock_probe.side_effect = [
            {"duration_seconds": 12.0, "has_video": False, "has_audio": True},
            {"duration_seconds": 12.0, "has_video": False, "has_audio": True},
            {"duration_seconds": 12.0, "has_video": True, "has_audio": True},
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            img_dir = Path(tmpdir) / "images"
            aud_dir = Path(tmpdir) / "audio"
            vid_dir = Path(tmpdir) / "video"
            final_vid = vid_dir / "final_video.mp4"
            srt_file = vid_dir / "subtitles.srt"

            def _fake_ffmpeg_run(*_args, **_kwargs):
                final_vid.write_bytes(b"fake-mp4-video-audio")
                return MagicMock(returncode=0, stderr="")

            mock_subprocess_run.side_effect = _fake_ffmpeg_run

            with patch("app.workflow.nodes.IMAGES_DIR", img_dir), patch(
                "app.workflow.nodes.AUDIO_DIR", aud_dir
            ), patch("app.workflow.nodes.VIDEO_DIR", vid_dir), patch(
                "app.workflow.nodes.FINAL_VIDEO_PATH", final_vid
            ), patch("app.workflow.nodes.SUBTITLES_SRT_PATH", srt_file), patch(
                "app.workflow.graph.load_dotenv"
            ), patch.dict(
                os.environ,
                {
                    "GROQ_API_KEY": "test-groq",
                    "LLM_MODEL": "openai/gpt-oss-120b",
                    "CLOUDFLARE_ACCOUNT_ID": "acc-123",
                    "CLOUDFLARE_API_TOKEN": "tok-123",
                    "CLOUDFLARE_IMAGE_MODEL": "@cf/black-forest-labs/flux-1-schnell",
                    "SARVAM_API_KEY": "sarvam-key",
                    "SARVAM_MODEL": "bulbul:v4-flash",
                    "SARVAM_SPEAKER": "shubh_enhi_ads",
                },
            ):
                result = graph.run_workflow(
                    "Solar energy is a clean and renewable source of power used across the world."
                )

                self.assertEqual(result["status"], "completed")
                self.assertIsNone(result["error_message"])
                self.assertEqual(result["hindi_script"], "साफ़ हिंदी स्क्रिप्ट।")
                self.assertEqual(len(result["generated_images"]), 3)
                self.assertTrue(Path(result["generated_audio"]).is_file())
                self.assertTrue(Path(result["generated_video"]).is_file())
                self.assertTrue(srt_file.is_file())
                self.assertGreaterEqual(len(result["subtitles"]), 1)

    @patch("app.workflow.nodes.SarvamAI")
    def test_11_sarvam_api_error_handling(self, mock_sarvam_cls: MagicMock) -> None:
        """generate_voiceover surfaces the actual Sarvam ApiError details."""
        mock_client = MagicMock()
        mock_client.text_to_speech.convert_stream.side_effect = nodes.ApiError(
            status_code=400, body={"message": "Invalid speaker"}
        )
        mock_sarvam_cls.return_value = mock_client

        with patch.dict(
            os.environ,
            {
                "SARVAM_API_KEY": "sarvam-key",
                "SARVAM_MODEL": "bulbul:v4-flash",
                "SARVAM_SPEAKER": "bad_speaker",
            },
        ):
            state = _base_state()
            state["hindi_script"] = "नमस्ते।"
            result = nodes.generate_voiceover(state)

            self.assertEqual(result["status"], "failed")
            self.assertIn("400", result["error_message"])
            self.assertIn("Invalid speaker", result["error_message"])


if __name__ == "__main__":
    unittest.main()
