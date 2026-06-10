import os
import shutil
from pathlib import Path
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from retrieval.retriever import build_rag_chain
from ingestion.chunker import chunk_documents
from retrieval.embedder import create_vector_store, load_vector_store

load_dotenv()

app = FastAPI(
    title="LocalMind API",
    description="A local RAG agent for document intelligence",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Global state ─────────────────────────────────────────────────────────────
rag_chain = None
agent_executor = None

# ── Keywords that signal the question needs web search ───────────────────────
# When a question contains any of these words, it gets routed to the
# agent which has both document search and web search tools.
# This means the user never has to think about which mode to use —
# the system detects intent automatically.
WEB_KEYWORDS = [
    "current", "now", "today", "latest", "recent",
    "2025", "2026", "as of", "right now", "this year",
    "currently", "nowadays", "at present", "new", "update",
    "updated", "news", "what happened", "still", "anymore"
]


def get_agent():
    """
    Lazily builds the agent executor on first use.

    Why lazy loading: The agent takes a few seconds to initialise
    because it loads the vector store and connects to Groq.
    Building it only when needed means server startup is fast
    and the agent is only loaded if a web-search question arrives.
    """
    global agent_executor
    if agent_executor is None:
        print("Building agent executor for web-enhanced question...")
        from agents.rag_agent import build_agent
        agent_executor = build_agent()
        print("Agent executor ready.")
    return agent_executor


@app.on_event("startup")
async def startup_event():
    global rag_chain
    print("Starting LocalMind API...")
    print("Loading RAG chain...")
    rag_chain = build_rag_chain()
    print("LocalMind API ready.")


# ── Request and response models ───────────────────────────────────────────────
class QuestionRequest(BaseModel):
    question: str
    chat_history: list = []


class AnswerResponse(BaseModel):
    answer: str
    status: str = "success"
    mode: str = "rag"  # "rag" or "agent" — tells frontend which mode was used


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/")
async def root():
    """Serves the main chat UI."""
    html_path = Path("frontend/index.html")
    if html_path.exists():
        return HTMLResponse(content=html_path.read_text(encoding="utf-8"))
    return {"status": "LocalMind API is running", "version": "1.0.0"}


@app.get("/health")
async def health_check():
    if rag_chain is None:
        raise HTTPException(status_code=503, detail="RAG chain not loaded yet")
    return {"status": "healthy", "rag_chain": "loaded"}


@app.post("/ask", response_model=AnswerResponse)
async def ask_question(request: QuestionRequest):
    """
    Main question-answering endpoint with automatic routing.

    How routing works:
    - Scans the question for keywords that signal current events
      or time-sensitive topics (current, now, today, latest, etc.)
    - If detected → routes to the agent which uses both document
      search and live web search to give a grounded current answer
    - If not detected → routes to the fast RAG chain which searches
      only the uploaded documents

    Why automatic routing: Users should not have to think about
    whether their question needs web search. The system detects
    intent from natural language and chooses the right tool.
    """
    if rag_chain is None:
        raise HTTPException(status_code=503, detail="RAG chain not loaded.")
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    try:
        question_lower = request.question.lower()
        needs_web = any(kw in question_lower for kw in WEB_KEYWORDS)

        if needs_web:
            # ── Agent mode: document + web search ──
            print(f"  → Routing to agent (web keywords detected)")
            agent = get_agent()
            response = agent.invoke({
                "input": request.question,
                "chat_history": []
            })
            answer = response["output"]
            mode = "agent"
        else:
            # ── RAG mode: document search only ──
            print(f"  → Routing to RAG chain (document-only question)")
            answer = rag_chain.invoke(request.question)
            mode = "rag"

        return AnswerResponse(answer=answer, mode=mode)

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """
    Accepts a PDF upload and adds it to the existing ChromaDB
    vector store incrementally.

    Includes duplicate detection — if the filename already exists
    in the data folder, returns a 409 conflict error rather than
    indexing the same document twice.
    """
    global rag_chain, agent_executor

    if not file.filename.endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are supported"
        )

    # Duplicate check
    file_path = Path("data") / file.filename
    if file_path.exists():
        raise HTTPException(
            status_code=409,
            detail=f"'{file.filename}' is already indexed. "
                   f"Delete it first if you want to re-upload."
        )

    try:
        # Step 1 — Save file
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        print(f"Saved: {file_path}")

        # Step 2 — Load and chunk only the new file
        from langchain_community.document_loaders import PyMuPDFLoader
        loader = PyMuPDFLoader(str(file_path))
        new_docs = loader.load()
        new_chunks = chunk_documents(new_docs)
        print(f"Created {len(new_chunks)} chunks")

        # Step 3 — Add to existing ChromaDB incrementally
        from langchain_chroma import Chroma
        from langchain_huggingface import HuggingFaceEmbeddings
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True}
        )
        existing_store = Chroma(
            persist_directory="chroma_db",
            embedding_function=embeddings
        )
        existing_store.add_documents(new_chunks)
        print(f"Added {len(new_chunks)} chunks to vector store")

        # Step 4 — Rebuild RAG chain and reset agent
        # Agent is reset to None so it rebuilds with the updated
        # vector store on the next web-search question
        rag_chain = build_rag_chain()
        agent_executor = None
        print("RAG chain rebuilt. Agent will rebuild on next use.")

        return {
            "status": "success",
            "filename": file.filename,
            "message": f"'{file.filename}' indexed — {len(new_chunks)} chunks added.",
            "chunks": len(new_chunks)
        }

    except Exception as e:
        if file_path.exists():
            file_path.unlink()
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")


@app.delete("/documents/{filename}")
async def delete_document(filename: str):
    """
    Deletes a document and rebuilds ChromaDB from remaining documents.

    Why full rebuild on delete: ChromaDB does not support efficient
    deletion by source file. Rebuilding from scratch is the cleanest
    approach — guarantees no orphaned chunks remain from the
    deleted document.
    """
    global rag_chain, agent_executor

    file_path = Path("data") / filename
    if not file_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"'{filename}' not found"
        )

    try:
        # Step 1 — Delete the file
        file_path.unlink()
        print(f"Deleted file: {filename}")

        # Step 2 — Wipe ChromaDB
        chroma_path = Path("chroma_db")
        if chroma_path.exists():
            shutil.rmtree(chroma_path)
        print("Cleared ChromaDB")

        # Step 3 — Rebuild from remaining documents
        remaining = list(Path("data").glob("*.pdf"))

        if remaining:
            print(f"Rebuilding from {len(remaining)} remaining documents...")
            from ingestion.loader import load_documents
            docs = load_documents("data")
            chunks = chunk_documents(docs)
            create_vector_store(chunks, persist_directory="chroma_db")
            print(f"Rebuilt ChromaDB with {len(chunks)} chunks")
            rag_chain = build_rag_chain()
        else:
            print("No documents remaining — RAG chain reset")
            rag_chain = None

        # Reset agent so it rebuilds with updated store
        agent_executor = None

        return {
            "status": "success",
            "message": f"'{filename}' deleted and index rebuilt.",
            "remaining_documents": len(remaining)
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error deleting: {str(e)}"
        )


@app.get("/documents")
async def list_documents():
    """Lists all PDF documents currently in the data folder."""
    data_path = Path("data")
    documents = [f.name for f in data_path.iterdir() if f.suffix == ".pdf"]
    return {"documents": documents, "count": len(documents)}