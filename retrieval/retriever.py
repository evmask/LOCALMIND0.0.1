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

    Why this is needed: Documents use technical or academic language.
    User questions use everyday language. These two vocabularies
    produce different vectors even when asking about the same concept.
    Query expansion bridges this gap by generating multiple phrasings
    that collectively cover both vocabularies.
    """
    prompt = f"""Generate 3 different search queries that would help find
information to answer this question. Use different vocabulary in each.
Return only the 3 queries, one per line, no numbering or labels.

Question: {question}"""

    response = llm.invoke([HumanMessage(content=prompt)])
    queries = [q.strip() for q in response.content.strip().split('\n') if q.strip()]
    queries.append(question)
    return queries[:4]


# ── Helper: Multi-query retrieval ───────────────────────────────────────────
def retrieve_with_expansion(question: str, retriever, llm) -> list:
    """
    Uses expand_query to search ChromaDB with multiple phrasings,
    then combines and deduplicates the results.

    Why deduplication matters: Different query phrasings often retrieve
    the same chunks. Without deduplication you send duplicate context
    to the LLM which wastes tokens and confuses the answer.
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

    Prompt improvements in this version:
    - Document-agnostic: no hardcoded book titles
    - Direct answers without preamble phrases
    - Handles current events questions by naming specific
      authoritative sources relevant to the exact topic
      rather than giving generic suggestions
    """

    vector_store = load_vector_store(persist_directory)

    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 8}
    )

    llm = ChatGroq(
        model="meta-llama/llama-4-scout-17b-16e-instruct",
        api_key=os.getenv("GROQ_API_KEY"),
        temperature=0.1
    )

    prompt = ChatPromptTemplate.from_template("""
You are a precise and helpful research assistant.
Answer the question using ONLY the information in the context below.

Rules:
- Answer directly and concisely without preamble phrases like
  "According to the documents", "Based on the context provided",
  or "The document states". Just answer the question.
- Where relevant, cite page numbers inline naturally like (p.12).
- If the question asks about current events, recent developments,
  or anything that may have changed after the document's publication
  date, clearly state what the document covers and what period it
  reflects, then name specific authoritative organisations, reports,
  databases, or websites that are directly relevant to the exact
  topic — not generic suggestions. For example, for African data
  protection name the specific national data protection authorities,
  for AI regulation name the specific regulatory bodies, for health
  data name the specific health agencies.
- If the context contains no relevant information at all, say so
  in one sentence and name the most relevant authoritative source
  for that specific topic.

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
        Runs multi-query expansion and returns the combined
        formatted context string for the prompt.
        """
        docs = retrieve_with_expansion(question, retriever, llm)
        return format_docs(docs)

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