import gradio as gr
import requests
import os
import time
from pathlib import Path

# ── API connection ──────────────────────────────────────────────────────────
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

# ── Custom CSS ──────────────────────────────────────────────────────────────
CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');

:root {
    --bg-primary: #0a0f1e;
    --bg-secondary: #0f1729;
    --bg-card: #141d35;
    --bg-card-hover: #1a2540;
    --accent-blue: #3b82f6;
    --accent-blue-bright: #60a5fa;
    --accent-glow: rgba(59, 130, 246, 0.15);
    --accent-cyan: #06b6d4;
    --text-primary: #f1f5f9;
    --text-secondary: #94a3b8;
    --text-muted: #475569;
    --border: rgba(59, 130, 246, 0.2);
    --border-bright: rgba(59, 130, 246, 0.5);
    --success: #10b981;
    --radius: 12px;
    --radius-sm: 8px;
    --font-display: 'Space Grotesk', sans-serif;
    --font-body: 'Inter', sans-serif;
}

* { box-sizing: border-box; }

body, .gradio-container {
    background: var(--bg-primary) !important;
    font-family: var(--font-body) !important;
    color: var(--text-primary) !important;
    min-height: 100vh;
}

/* ── Animated background grid ── */
.gradio-container::before {
    content: '';
    position: fixed;
    top: 0; left: 0;
    width: 100%; height: 100%;
    background-image:
        linear-gradient(rgba(59, 130, 246, 0.03) 1px, transparent 1px),
        linear-gradient(90deg, rgba(59, 130, 246, 0.03) 1px, transparent 1px);
    background-size: 50px 50px;
    pointer-events: none;
    z-index: 0;
    animation: gridPulse 8s ease-in-out infinite;
}

@keyframes gridPulse {
    0%, 100% { opacity: 0.5; }
    50% { opacity: 1; }
}

/* ── Header ── */
.localmind-header {
    text-align: center;
    padding: 48px 24px 32px;
    position: relative;
    z-index: 1;
}

.localmind-logo-icon {
    width: 56px;
    height: 56px;
    background: linear-gradient(135deg, var(--accent-blue), var(--accent-cyan));
    border-radius: 16px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-size: 28px;
    animation: iconFloat 3s ease-in-out infinite;
    box-shadow: 0 0 32px var(--accent-glow);
    margin-bottom: 16px;
}

@keyframes iconFloat {
    0%, 100% { transform: translateY(0px); }
    50% { transform: translateY(-6px); }
}

.localmind-title {
    font-family: var(--font-display) !important;
    font-size: 2.8rem !important;
    font-weight: 700 !important;
    background: linear-gradient(135deg, #f1f5f9 30%, var(--accent-blue-bright));
    -webkit-background-clip: text !important;
    -webkit-text-fill-color: transparent !important;
    background-clip: text !important;
    margin: 0 !important;
    letter-spacing: -1px;
    line-height: 1.1 !important;
}

.localmind-subtitle {
    font-size: 1rem !important;
    color: var(--text-secondary) !important;
    margin-top: 10px !important;
    font-weight: 400 !important;
    letter-spacing: 0.3px;
    max-width: 480px;
    margin-left: auto !important;
    margin-right: auto !important;
}

/* ── Status bar ── */
.status-bar textarea {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
    color: var(--text-secondary) !important;
    font-family: var(--font-body) !important;
    font-size: 0.875rem !important;
    padding: 12px 16px !important;
    transition: border-color 0.3s ease !important;
}

.status-bar textarea:hover {
    border-color: var(--border-bright) !important;
}

/* ── Cards ── */
.card {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
    padding: 4px !important;
    transition: all 0.3s ease !important;
    position: relative !important;
    overflow: hidden !important;
}

.card:hover {
    border-color: var(--border-bright) !important;
    background: var(--bg-card-hover) !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3) !important;
}

/* ── Section labels ── */
.section-label {
    font-family: var(--font-display) !important;
    font-size: 0.7rem !important;
    font-weight: 600 !important;
    letter-spacing: 1.5px !important;
    text-transform: uppercase !important;
    color: var(--accent-blue-bright) !important;
    margin-bottom: 10px !important;
    margin-top: 4px !important;
    display: flex;
    align-items: center;
    gap: 8px;
}

.section-label::after {
    content: '';
    flex: 1;
    height: 1px;
    background: var(--border);
}

/* ── Input fields ── */
textarea, input[type="text"] {
    background: var(--bg-secondary) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-sm) !important;
    color: var(--text-primary) !important;
    font-family: var(--font-body) !important;
    font-size: 0.95rem !important;
    transition: border-color 0.2s ease, box-shadow 0.2s ease !important;
}

textarea:focus, input[type="text"]:focus {
    border-color: var(--accent-blue) !important;
    box-shadow: 0 0 0 3px var(--accent-glow) !important;
    outline: none !important;
}

/* ── Primary buttons ── */
.gr-button-primary {
    background: linear-gradient(135deg, var(--accent-blue), #2563eb) !important;
    border: none !important;
    border-radius: var(--radius-sm) !important;
    color: white !important;
    font-family: var(--font-display) !important;
    font-weight: 600 !important;
    font-size: 0.875rem !important;
    letter-spacing: 0.3px !important;
    transition: all 0.2s ease !important;
}

.gr-button-primary:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 20px rgba(59, 130, 246, 0.4) !important;
}

.gr-button-primary:active {
    transform: translateY(0px) !important;
}

/* ── Secondary buttons ── */
.gr-button-secondary {
    background: transparent !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-sm) !important;
    color: var(--text-secondary) !important;
    font-family: var(--font-body) !important;
    font-size: 0.8rem !important;
    transition: all 0.2s ease !important;
}

.gr-button-secondary:hover {
    border-color: var(--accent-blue) !important;
    color: var(--accent-blue-bright) !important;
    background: var(--accent-glow) !important;
}

/* ── Chat messages ── */
.message {
    border-radius: var(--radius) !important;
    font-family: var(--font-body) !important;
    font-size: 0.95rem !important;
    line-height: 1.65 !important;
    animation: messageSlide 0.3s ease-out;
}

@keyframes messageSlide {
    from { opacity: 0; transform: translateY(8px); }
    to   { opacity: 1; transform: translateY(0);   }
}

/* ── Chatbot container ── */
.chatbot {
    background: var(--bg-secondary) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
}

/* ── File upload ── */
.upload-area {
    border: 2px dashed var(--border) !important;
    border-radius: var(--radius) !important;
    background: var(--bg-secondary) !important;
    transition: all 0.3s ease !important;
}

.upload-area:hover {
    border-color: var(--accent-blue) !important;
    background: var(--accent-glow) !important;
}

/* ── Document list ── */
.doc-list textarea {
    font-family: var(--font-body) !important;
    font-size: 0.875rem !important;
    color: var(--text-secondary) !important;
    line-height: 1.8 !important;
}

/* ── Labels ── */
label, .gr-block-label {
    color: var(--text-secondary) !important;
    font-size: 0.8rem !important;
    font-weight: 500 !important;
    letter-spacing: 0.3px !important;
    font-family: var(--font-body) !important;
}

/* ── Footer ── */
.localmind-footer {
    text-align: center;
    padding: 24px;
    color: var(--text-muted) !important;
    font-size: 0.8rem !important;
    border-top: 1px solid var(--border);
    margin-top: 24px;
}

.localmind-footer span {
    color: var(--accent-blue-bright);
}

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: var(--bg-secondary); }
::-webkit-scrollbar-thumb {
    background: var(--border-bright);
    border-radius: 3px;
}
::-webkit-scrollbar-thumb:hover { background: var(--accent-blue); }

/* ── Hide Gradio branding ── */
footer { display: none !important; }
"""


def ask_question(message: str, history: list) -> str:
    """
    Sends a question to the FastAPI backend and returns the answer.

    Why this signature: Gradio's ChatInterface expects (message, history)
    and a string return. Gradio manages history automatically.
    """
    if not message.strip():
        return "Please enter a question."

    try:
        response = requests.post(
            f"{API_URL}/ask",
            json={"question": message, "chat_history": []},
            timeout=120
        )

        if response.status_code == 200:
            return response.json()["answer"]
        else:
            return f"⚠️ {response.json().get('detail', 'Unknown error')}"

    except requests.exceptions.ConnectionError:
        return "🔴 Cannot connect to LocalMind API. Make sure the server is running."
    except requests.exceptions.Timeout:
        return "⏱️ Request timed out. Please try again."
    except Exception as e:
        return f"❌ Unexpected error: {str(e)}"


def upload_pdf(file) -> str:
    """
    Uploads a PDF file to the FastAPI backend for processing.

    Why 300s timeout: Large documents take time to chunk and embed
    on an 8GB machine. 300 seconds prevents premature timeouts.
    """
    if file is None:
        return "No file selected."

    try:
        with open(file.name, "rb") as f:
            response = requests.post(
                f"{API_URL}/upload",
                files={"file": (Path(file.name).name, f, "application/pdf")},
                timeout=300
            )

        if response.status_code == 200:
            data = response.json()
            return f"✅ {data['message']}"
        else:
            return f"❌ Upload failed: {response.json().get('detail', 'Unknown error')}"

    except requests.exceptions.Timeout:
        return "⚠️ Still processing — check the server terminal."
    except Exception as e:
        return f"❌ Error: {str(e)}"


def upload_and_refresh(file) -> tuple:
    """
    Combines upload and document list refresh into one function.

    Why combined: A 2 second pause after upload guarantees ChromaDB
    and the RAG chain are fully updated before Gradio reads the
    document list. Returns a tuple mapped to two output components.
    """
    status = upload_pdf(file)
    time.sleep(2)
    docs = get_documents()
    return status, docs


def check_api_status() -> str:
    """
    Checks whether the FastAPI backend is running and healthy.
    Called on page load and on refresh button click.
    """
    try:
        response = requests.get(f"{API_URL}/health", timeout=5)
        if response.status_code == 200:
            return "🟢  Connected — RAG chain loaded and ready"
        else:
            return "🟡  API running — RAG chain still loading"
    except requests.exceptions.ConnectionError:
        return "🔴  Cannot connect — start the API server first"
    except requests.exceptions.Timeout:
        return "🔴  API not responding — check the uvicorn terminal"


def get_documents() -> str:
    """
    Fetches and displays the list of documents in the knowledge base.
    """
    try:
        response = requests.get(f"{API_URL}/documents", timeout=5)
        if response.status_code == 200:
            data = response.json()
            docs = data["documents"]
            if docs:
                doc_list = "\n".join([f"  📄  {doc}" for doc in docs])
                return f"{data['count']} document(s) indexed\n\n{doc_list}"
            else:
                return "No documents yet.\nUpload a PDF to get started."
        else:
            return "Could not fetch document list."
    except Exception:
        return "Could not connect to API."


# ── Gradio interface ──────────────────────────────────────────────────────────
with gr.Blocks(title="LocalMind — Document Intelligence") as demo:

    # ── Header ──
    gr.HTML("""
    <div class="localmind-header">
        <div class="localmind-logo-icon">🧠</div>
        <div class="localmind-title">LocalMind</div>
        <div class="localmind-subtitle">
            AI-powered document intelligence —
            ask anything, get grounded answers
        </div>
    </div>
    """)

    # ── Status bar ──
    with gr.Row():
        with gr.Column(scale=4):
            status_display = gr.Textbox(
                value=check_api_status(),
                show_label=False,
                interactive=False,
                container=False,
                elem_classes=["status-bar"]
            )
        with gr.Column(scale=1, min_width=160):
            refresh_btn = gr.Button(
                "↻  Refresh Status",
                variant="secondary",
                size="sm"
            )

    # ── Main layout ──
    with gr.Row(equal_height=True):

        # ── Chat column ──
        with gr.Column(scale=3):
            gr.HTML('<div class="section-label">💬 &nbsp; Conversation</div>')
            chat = gr.ChatInterface(
                fn=ask_question,
                chatbot=gr.Chatbot(
                    height=460,
                    show_label=False,
                    avatar_images=(
                        None,
                        "https://api.dicebear.com/7.x/bottts/svg"
                        "?seed=localmind&backgroundColor=3b82f6"
                    ),
                    elem_classes=["chatbot"]
                ),
                textbox=gr.Textbox(
                    placeholder="Ask a question about your documents...",
                    container=False,
                    scale=7
                ),
                examples=[
                    "What are the eight types of intelligence?",
                    "How does Gardner define musical intelligence?",
                    "What is a neural network?",
                    "How does machine learning differ from traditional programming?",
                    "What criteria did Gardner use to identify each intelligence?"
                ],
                cache_examples=False,
                submit_btn="Send  →",
                stop_btn="⏹  Stop"
            )

        # ── Right panel ──
        with gr.Column(scale=1, min_width=280):

            # Knowledge base
            gr.HTML('<div class="section-label">📚 &nbsp; Knowledge Base</div>')
            with gr.Group(elem_classes=["card"]):
                doc_display = gr.Textbox(
                    value=get_documents(),
                    show_label=False,
                    interactive=False,
                    lines=7,
                    max_lines=10,
                    elem_classes=["doc-list"]
                )
                refresh_docs_btn = gr.Button(
                    "↻  Refresh",
                    variant="secondary",
                    size="sm"
                )

            gr.HTML("<br>")

            # Upload section
            gr.HTML('<div class="section-label">➕ &nbsp; Add Document</div>')
            with gr.Group(elem_classes=["card"]):
                file_upload = gr.File(
                    label="Drop PDF here or click to browse",
                    file_types=[".pdf"],
                    elem_classes=["upload-area"]
                )
                upload_btn = gr.Button(
                    "📤  Upload & Index",
                    variant="primary",
                    size="lg"
                )
                upload_status = gr.Textbox(
                    show_label=False,
                    interactive=False,
                    lines=2,
                    placeholder="Upload status will appear here...",
                    container=False
                )

    # ── Footer ──
    gr.HTML("""
    <div class="localmind-footer">
        Built with
        <span>LangChain</span> ·
        <span>ChromaDB</span> ·
        <span>Groq</span> ·
        <span>FastAPI</span> ·
        <span>Gradio</span>
        &nbsp;|&nbsp; LocalMind v1.0
    </div>
    """)

    # ── Button actions ──
    refresh_btn.click(
        fn=check_api_status,
        outputs=status_display
    )

    refresh_docs_btn.click(
        fn=get_documents,
        outputs=doc_display
    )

    upload_btn.click(
        fn=upload_and_refresh,
        inputs=file_upload,
        outputs=[upload_status, doc_display]
    )


# ── Launch ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Starting LocalMind Gradio interface...")
    print(f"Connecting to API at: {API_URL}")
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
        css=CUSTOM_CSS
    )