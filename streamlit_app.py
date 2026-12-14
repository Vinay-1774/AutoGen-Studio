"""Streamlit chatbot frontend for AutoGen-Studio.

Provides a simple chat interface where the user pastes article or document text
and the integrated LangGraph workflow generates a narration script, scenes,
AI images, Hindi voiceover, and Hindi subtitles.
"""

from pathlib import Path
from typing import Any

import streamlit as st

from app.workflow import run_workflow

st.set_page_config(
    page_title="AutoGen-Studio",
    page_icon="🎬",
    layout="centered",
)


def _render_slideshow_result(result: dict[str, Any]) -> None:
    """Display the generated slideshow assets inside the chat message."""
    narration_script = result.get("narration_script", "")
    scenes = result.get("scenes", [])
    images = result.get("generated_images", [])
    audio_path = result.get("generated_audio", "")
    subtitles = result.get("subtitles", [])
    video_path = result.get("generated_video", "")

    if video_path:
        st.subheader("Final Video")
        if Path(video_path).exists():
            st.video(video_path)
        else:
            st.warning(f"Video file not found: {video_path}")

    if narration_script:
        with st.expander("Narration Script", expanded=False):
            st.write(narration_script)

    if images:
        st.subheader("Slideshow Scenes")
        for index, img_path in enumerate(images, start=1):
            scene = scenes[index - 1] if index - 1 < len(scenes) else {}
            description = scene.get("description", f"Scene {index}")
            if Path(img_path).exists():
                st.image(img_path, caption=f"Scene {index}: {description}", use_container_width=True)
            else:
                st.warning(f"Image file not found: {img_path}")

    if audio_path:
        st.subheader("Hindi Voiceover")
        if Path(audio_path).exists():
            st.audio(audio_path)
        else:
            st.warning(f"Audio file not found: {audio_path}")

    if subtitles:
        with st.expander("Hindi Subtitles & Slide Timing", expanded=True):
            current_scene = None
            for sub in subtitles:
                scene_num = sub.get("scene_number")
                scene_title = sub.get("scene_title", "")
                time_range = f"[{sub.get('start_time')} → {sub.get('end_time')}]"
                if scene_num and scene_num != current_scene:
                    current_scene = scene_num
                    title_part = f" – {scene_title}" if scene_title else ""
                    st.markdown(f"{time_range} **स्लाइड {scene_num}{title_part}**")
                    st.markdown(sub.get("text", ""))
                else:
                    st.markdown(f"{time_range} {sub.get('text', '')}")


def main() -> None:
    """Render the Streamlit chat interface and handle user prompts."""
    st.title("🎬 AutoGen-Studio")
    st.caption(
        "Paste an article or document in the chat to generate a slideshow "
        "with AI images, Hindi voiceover, and subtitles."
    )

    with st.sidebar:
        st.header("Controls")
        if st.button("Clear Chat"):
            st.session_state.messages = []
            st.rerun()

    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": (
                    "Hi! Paste any article or document text (at least 50 characters), "
                    "and I will run the LangGraph workflow to create your slideshow."
                ),
            }
        ]

    # Display previous chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("result"):
                _render_slideshow_result(message["result"])

    # Handle new user input
    if prompt := st.chat_input("Paste your article or document text here..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner(
                "Running LangGraph workflow (script → scenes → images → Hindi voiceover → subtitles → MP4 video)..."
            ):
                result = run_workflow(prompt)

            if result.get("status") == "failed" or result.get("error_message"):
                error_msg = result.get("error_message") or "Workflow failed."
                st.error(error_msg)
                st.session_state.messages.append(
                    {"role": "assistant", "content": f"❌ {error_msg}"}
                )
            else:
                success_msg = "Your slideshow assets are ready!"
                st.success(success_msg)
                _render_slideshow_result(result)
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": success_msg,
                        "result": result,
                    }
                )


if __name__ == "__main__":
    main()
