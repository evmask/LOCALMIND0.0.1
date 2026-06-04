import os
from typing import List

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from agents.rag_agent import RAGAgent


class QueryRequest(BaseModel):
    question: str


class QueryResponse(BaseModel):
    answer: str
    sources: List[dict]


app = FastAPI(title="LocalMind RAG API")

agent = RAGAgent(
    source_dir=os.getenv("INGESTION_SOURCE_DIR", "./data"),
    chunk_size=int(os.getenv("CHUNK_SIZE", "500")),
    chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "100")),
    top_k=int(os.getenv("TOP_K", "5")),
    embedding_model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"),
)


@app.on_event("startup")
async def startup_event() -> None:
    agent.build_index()


@app.post("/query", response_model=QueryResponse)
def query_endpoint(payload: QueryRequest) -> QueryResponse:
    if not payload.question.strip():
        raise HTTPException(status_code=400, detail="Question must not be empty")

    results = agent.query(payload.question)
    answer = agent.answer(payload.question)

    return QueryResponse(
        answer=answer,
        sources=[
            {
                "id": item["id"],
                "metadata": item["metadata"],
                "score": item["score"],
            }
            for item in results
        ],
    )
