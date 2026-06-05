import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from retrieval.embedder import load_vector_store

load_dotenv()

def build_rag_chain(persist_directory: str = "chroma_db"):
    """
    Builds a complete RAG chain that:
    1. Takes a question
    2. Retrieves relevant chunks from ChromaDB
    3. Passes chunks + question to the LLM
    4. Returns a grounded answer
    """

    # Load the vector store from disk
    vector_store = load_vector_store(persist_directory)

    # Convert vector store into a retriever
    # k=4 means fetch the 4 most relevant chunks per question
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4}
    )

    # Connect to Groq LLM
    llm = ChatGroq(
        model="llama-3.1-8b-instant",
        api_key=os.getenv("GROQ_API_KEY"),
        temperature=0.1
    )

    # The prompt template — this is what gets sent to the LLM
    # {context} = the retrieved chunks
    # {question} = the user's question
    prompt = ChatPromptTemplate.from_template("""
You are an intelligent assistant answering questions about a document.
Use ONLY the context provided below to answer the question.
If the answer is not in the context, say "I could not find this information in the document."
Be specific and cite relevant details from the context.

Context:
{context}

Question: {question}

Answer:""")

    def format_docs(docs):
        """Combine retrieved chunks into a single context string."""
        return "\n\n".join([
            f"[Page {doc.metadata.get('page', 'unknown')}]: {doc.page_content}"
            for doc in docs
        ])

    # Build the chain using LangChain's pipe operator
    # Question → retriever → format → prompt → LLM → parse output
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain


if __name__ == "__main__":
    print("Building RAG chain...")
    chain = build_rag_chain()

    # Test questions about Howard Gardner's book
    questions = [
        "What are the different types of intelligence according to Gardner?",
        "How does Gardner define musical intelligence?",
        "What is the relationship between intelligence and the brain?"
    ]

    for question in questions:
        print(f"\n{'='*50}")
        print(f"Question: {question}")
        print(f"{'='*50}")
        answer = chain.invoke(question)
        print(f"Answer: {answer}")