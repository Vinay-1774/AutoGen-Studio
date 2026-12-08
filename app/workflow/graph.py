"""LangGraph workflow definition and runner for AutoGen-Studio.

This file connects all the independent node functions from `nodes.py`
into a `StateGraph`, adds conditional error routing so the workflow
stops early if any step fails, and provides `run_workflow()` to execute it.
"""

from typing import Any

from dotenv import load_dotenv
from langgraph.graph import END, START, StateGraph

from app.workflow.nodes import (
    assemble_video,
    finalize_output,
    generate_images,
    generate_scenes,
    generate_subtitles,
    generate_voiceover,
    prepare_content,
    receive_content,
    translate_to_hindi,
)
from app.workflow.state import GraphState


def _route_on_status(state: GraphState) -> str:
    """Route to END if the current node failed, otherwise continue."""
    if state.get("status") == "failed" or state.get("error_message"):
        return "stop"
    return "continue"


def build_workflow() -> Any:
    """Build and compile the AutoGen-Studio LangGraph StateGraph."""
    graph = StateGraph(GraphState)

    # Register all workflow nodes in execution order
    pipeline = [
        ("receive_content", receive_content),
        ("prepare_content", prepare_content),
        ("generate_scenes", generate_scenes),
        ("generate_images", generate_images),
        ("translate_to_hindi", translate_to_hindi),
        ("generate_voiceover", generate_voiceover),
        ("generate_subtitles", generate_subtitles),
        ("assemble_video", assemble_video),
        ("finalize_output", finalize_output),
    ]

    for name, node_fn in pipeline:
        graph.add_node(name, node_fn)

    # Start at receive_content
    graph.add_edge(START, "receive_content")

    # Connect each step to the next with conditional failure routing
    for index in range(len(pipeline) - 1):
        current_node = pipeline[index][0]
        next_node = pipeline[index + 1][0]
        graph.add_conditional_edges(
            current_node,
            _route_on_status,
            {
                "continue": next_node,
                "stop": END,
            },
        )

    # Finalize always leads to END
    graph.add_edge("finalize_output", END)

    return graph.compile()


# Compiled workflow instance ready for reuse
slideshow_workflow = build_workflow()


def run_workflow(user_content: str) -> GraphState:
    """Invoke the slideshow workflow with user-provided text and return the final state."""
    # Reload .env so edits to API keys or models take effect without restarting Streamlit
    load_dotenv(override=True)
    initial_state: GraphState = {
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
    return slideshow_workflow.invoke(initial_state)
