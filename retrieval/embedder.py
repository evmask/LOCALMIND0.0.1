import os
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

def get_embeddings():
    """
    Returns the embedding model.
    Runs entirely on CPU.
    """
    print("Loading embedding model...")

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

    print("Embedding model loaded.")
    return embeddings


def create_vector_store(chunks: list, persist_directory: str = "chroma_db") -> Chroma:
    """
    Takes document chunks, embeds them, and stores them
    in a local ChromaDB vector database.
    """
    print(f"\nEmbedding {len(chunks)} chunks into ChromaDB...")
    print("This may take a few minutes on first run...")

    embeddings = get_embeddings()

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_directory
    )

    count = vector_store._collection.count()
    print(f"Vector store created with {count} chunks")
    print(f"Saved to: {persist_directory}/")

    return vector_store


def load_vector_store(persist_directory: str = "chroma_db") -> Chroma:
    """
    Loads an existing ChromaDB vector store from disk.
    Use this on subsequent runs to avoid re-embedding.
    """
    print("Loading existing vector store...")

    embeddings = get_embeddings()

    vector_store = Chroma(
        persist_directory=persist_directory,
        embedding_function=embeddings
    )

    count = vector_store._collection.count()
    print(f"Loaded {count} chunks from {persist_directory}/")
    return vector_store


if __name__ == "__main__":
    from ingestion.loader import load_documents
    from ingestion.chunker import chunk_documents

    docs = load_documents("data")
    chunks = chunk_documents(docs)

    vector_store = create_vector_store(chunks)

    print("\n--- Testing similarity search ---")
    query = "What are the different types of intelligence?"
    results = vector_store.similarity_search(query, k=3)

    print(f"Query: {query}")
    print(f"\nTop 3 most relevant chunks:\n")

    for i, doc in enumerate(results):
        print(f"Result {i+1} (page {doc.metadata.get('page', 'unknown')}):")
        print(doc.page_content[:300])
        print("-" * 40)