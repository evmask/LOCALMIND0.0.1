from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

def chunk_documents(documents: list, chunk_size: int = 1000, chunk_overlap: int = 200) -> list:
    """
    Splits a list of Document objects into smaller overlapping chunks.
    
    chunk_size: maximum characters per chunk
    chunk_overlap: how many characters overlap between consecutive chunks
    """

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    chunks = splitter.split_documents(documents)

    print(f"Original pages: {len(documents)}")
    print(f"Total chunks created: {len(chunks)}")
    print(f"Average chunk size: {sum(len(c.page_content) for c in chunks) // len(chunks)} characters")

    return chunks


# Test the chunker when this file is run directly
if __name__ == "__main__":
    from ingestion.loader import load_documents

    # Load the documents first
    docs = load_documents("data")

    # Then chunk them
    chunks = chunk_documents(docs)

    # Preview the first chunk
    print("\n--- First chunk preview ---")
    print(chunks[0].page_content)
    print("\n--- Chunk metadata ---")
    print(chunks[0].metadata)

    # Preview the second chunk to see the overlap
    print("\n--- Second chunk preview (notice overlap with first) ---")
    print(chunks[1].page_content[:200])