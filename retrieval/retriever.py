import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage
from retrieval.embedder import load_vector_store

load_dotenv()


# ── Helper: Query Expansion ─────────────────────────────────────────────────
def expand_query(question: str, llm) -> list:
    """
    Generates multiple phrasings of the same question to improve retrieval.

    Why this is needed: Gardner's book uses academic language from 1983.
    User questions use everyday modern language. These two vocabularies
    produce different vectors even when asking about the same concept.

    Example:
    User asks: "What are the eight types of intelligence?"
    Book says: "seven relatively autonomous intellectual competences"

    These phrases mean the same thing but produce different vectors.
    Query expansion bridges this gap by generating multiple phrasings
    that collectively cover both vocabularies.

    Where it fits in the pipeline:
    User question → expand_query() → 4 search queries → ChromaDB
    → combined unique chunks → LLM → answer
    """
    prompt = f"""Generate 3 different search queries that would help find 
information to answer this question. Use different vocabulary in each.
Return only the 3 queries, one per line, no numbering or labels.

Question: {question}"""

    response = llm.invoke([HumanMessage(content=prompt)])
    queries = [q.strip() for q in response.content.strip().split('\n') if q.strip()]
    queries.append(question)  # Always include the original question
    return queries[:4]  # Cap at 4 to control API usage


# ── Helper: Multi-query retrieval ───────────────────────────────────────────
def retrieve_with_expansion(question: str, retriever, llm) -> list:
    """
    Uses expand_query to search ChromaDB with multiple phrasings,
    then combines and deduplicates the results.

    Why deduplication matters: Different query phrasings often retrieve
    the same chunks. Without deduplication you'd send duplicate context
    to the LLM which wastes tokens and confuses the answer.

    Returns a list of unique Document objects.
    """
    queries = expand_query(question, llm)
    print(f"  Expanded to {len(queries)} queries:")
    for q in queries:
        print(f"    → {q}")

    seen_contents = set()
    unique_docs = []

    for query in queries:
        docs = retriever.invoke(query)
        for doc in docs:
            # Use first 100 chars as a fingerprint to detect duplicates
            fingerprint = doc.page_content[:100]
            if fingerprint not in seen_contents:
                seen_contents.add(fingerprint)
                unique_docs.append(doc)

    print(f"  Retrieved {len(unique_docs)} unique chunks across all queries")
    return unique_docs


# ── Main chain builder ───────────────────────────────────────────────────────
def build_rag_chain(persist_directory: str = "chroma_db"):
    """
    Builds a complete RAG chain that:
    1. Takes a question
    2. Expands it into multiple queries
    3. Retrieves relevant chunks from ChromaDB for all queries
    4. Deduplicates the chunks
    5. Passes combined context + question to the LLM
    6. Returns a grounded answer
    """

    vector_store = load_vector_store(persist_directory)

    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 8}  # Increased from 4 to 8 for better coverage
    )

    llm = ChatGroq(
        model="meta-llama/llama-4-scout-17b-16e-instruct",
        api_key=os.getenv("GROQ_API_KEY"),
        temperature=0.1
    )

    # Updated prompt — handles partial information gracefully
    # instead of refusing to answer when context is imperfect
    prompt = ChatPromptTemplate.from_template("""
You are an intelligent assistant answering questions about Howard Gardner's
book 'Frames of Mind: The Theory of Multiple Intelligences'.

Use the context provided below to answer the question as completely as possible.
If the context contains partial information, use what is available and clearly
indicate what aspects you found vs what may need further research.
If the context contains NO relevant information at all, say so briefly and
suggest what chapter or topic might contain the answer.

Always cite page numbers when referencing specific content.

Context:
{context}

Question: {question}

Answer:""")

    def format_docs(docs):
        """Combines retrieved chunks into a single context string."""
        return "\n\n".join([
            f"[Page {doc.metadata.get('page', 'unknown')}]: {doc.page_content}"
            for doc in docs
        ])

    def expanded_retrieval(question: str) -> str:
        """
        This function replaces the simple retriever in the chain.
        Instead of one search it does multi-query search and
        returns the combined formatted context string.

        Why a wrapper function: LangChain's pipe operator expects
        each step to accept and return specific types. Wrapping
        retrieve_with_expansion in a plain function makes it
        compatible with the chain's pipe syntax.
        """
        docs = retrieve_with_expansion(question, retriever, llm)
        return format_docs(docs)

    # Build the chain
    # Note: expanded_retrieval replaces the simple retriever | format_docs
    # that we had before. Everything else stays the same.
    rag_chain = (
        {"context": expanded_retrieval, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain


# ── Test block ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Building RAG chain with query expansion...")
    chain = build_rag_chain()

    questions = [
        "What are the eight types of intelligence according to Gardner?",
        "How does Gardner define musical intelligence?",
        "What is the relationship between intelligence and the brain?"
    ]

    for question in questions:
        print(f"\n{'='*50}")
        print(f"Question: {question}")
        print(f"{'='*50}")
        answer = chain.invoke(question)
        print(f"Answer: {answer}")