"""Gradio UI composition for Kurama LocalAgent."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import gradio as gr

from gradio_app.callbacks import (
    approve_action,
    clear_all,
    display_user_message,
    reject_action,
    send_message,
)


with gr.Blocks() as demo:

    gr.Markdown(
        """
# 🦊 Kurama LocalAgent

Local developer and research agent
"""
    )

    # ========================================================
    # Hidden Session State
    # ========================================================

    agent_state = gr.State(
        value=[]
    )

    pending_state = gr.State(
        value=None
    )

    activity_state = gr.State(
        value=[]
    )

    staged_message_state = gr.State(
        value=""
    )

    chatbot = gr.Chatbot(
        # Let the conversation grow with the page so only the browser
        # owns vertical scrolling. A fixed height creates a second,
        # nested scrollbar while queued events show "processing".
        height=None,
        max_height=None,
    )

    # Collapsed by default so the activity log occupies only one row.
    with gr.Accordion(
        label="🔧 Tool Activity",
        open=False,
    ):
        activity_panel = gr.Markdown(
            value="_No tool activity yet._"
        )

    message_box = gr.Textbox(
        placeholder=(
            "Ask Kurama about your "
            "workspace, code, or research..."
        ),
        label="Message",
    )

    with gr.Row():

        send_button = gr.Button(
            "Send",
            variant="primary",
        )

        clear_button = gr.Button(
            "Clear"
        )

    approval_panel = gr.Markdown(
        value=""
    )

    with gr.Row():

        approve_button = gr.Button(
            "✓ Approve",
            variant="primary",
            visible=False,
        )

        reject_button = gr.Button(
            "✗ Reject",
            variant="stop",
            visible=False,
        )

    # ========================================================
    # Send message
    # ========================================================

    send_event = send_button.click(
        fn=display_user_message,

        inputs=[
            message_box,
            chatbot,
            pending_state,
        ],

        outputs=[
            chatbot,
            message_box,
            staged_message_state,
        ],
        queue=False,
    )

    send_event.then(
        fn=send_message,

        inputs=[
            staged_message_state,
            chatbot,
            agent_state,
            pending_state,
            activity_state,
        ],

        outputs=[
            chatbot,
            agent_state,
            pending_state,
            activity_state,
            activity_panel,
            approval_panel,
            approve_button,
            reject_button,
            message_box,
        ],
    )

    submit_event = message_box.submit(
        fn=display_user_message,

        inputs=[
            message_box,
            chatbot,
            pending_state,
        ],

        outputs=[
            chatbot,
            message_box,
            staged_message_state,
        ],
        queue=False,
    )

    submit_event.then(
        fn=send_message,

        inputs=[
            staged_message_state,
            chatbot,
            agent_state,
            pending_state,
            activity_state,
        ],

        outputs=[
            chatbot,
            agent_state,
            pending_state,
            activity_state,
            activity_panel,
            approval_panel,
            approve_button,
            reject_button,
            message_box,
        ],
    )

    # ========================================================
    # Approve
    # ========================================================

    approve_button.click(
        fn=approve_action,

        inputs=[
            chatbot,
            agent_state,
            pending_state,
            activity_state,
        ],

        outputs=[
            chatbot,
            agent_state,
            pending_state,
            activity_state,
            activity_panel,
            approval_panel,
            approve_button,
            reject_button,
        ],
    )

    # ========================================================
    # Reject
    # ========================================================

    reject_button.click(
        fn=reject_action,

        inputs=[
            chatbot,
            agent_state,
            pending_state,
            activity_state,
        ],

        outputs=[
            chatbot,
            agent_state,
            pending_state,
            activity_state,
            activity_panel,
            approval_panel,
            approve_button,
            reject_button,
        ],
    )

    # ========================================================
    # Clear
    # ========================================================

    clear_button.click(
        fn=clear_all,

        outputs=[
            chatbot,
            agent_state,
            pending_state,
            activity_state,
            activity_panel,
            approval_panel,
            approve_button,
            reject_button,
            message_box,
        ],
    )


if __name__ == "__main__":
    demo.launch()

