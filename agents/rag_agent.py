import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_classic.agents import AgentExecutor, create_tool_calling_agent
from langchain_community.tools import DuckDuckGoSearchRun
from langchain.tools import tool
from retrieval.embedder import load_vector_store

load_dotenv()

# Load vector store once at module level
vector_store = load_vector_store("chroma_db")
retriever = vector_store.as_retriever(search_kwargs={"k": 4})

@tool
def search_document(query: str) -> str:
    """Search Howard Gardner's book Frames of Mind: The Theory of Multiple
    Intelligences. Use this for questions about Gardner's theories, specific
    types of intelligence, his research methodology, or anything covered
    in the book. Input should be a search query string."""
    docs = retriever.invoke(query)
    if not docs:
        return "No relevant information found in the document."
    results = []
    for doc in docs:
        page = doc.metadata.get('page', 'unknown')
        results.append(f"[Page {page}]: {doc.page_content}")
    return "\n\n".join(results)


@tool
def search_web(query: str) -> str:
    """Search the internet for current information, recent research, news,
    or anything not covered in Gardner's book. Use this for recent
    developments, comparisons with other theories, or general knowledge
    questions. Input should be a search query string."""
    search = DuckDuckGoSearchRun()
    return search.run(query)


def build_agent():
    """Builds a ReAct agent with document and web search tools."""

    llm = ChatGroq(
    model="meta-llama/llama-4-scout-17b-16e-instruct",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0.1
)

    tools = [search_document, search_web]

    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are an intelligent research assistant with access
        to two tools:
        - search_document: searches Howard Gardner's book on Multiple Intelligences
        - search_web: searches the internet for current information

        Always think carefully about which tool to use:
        - Use search_document for anything related to Gardner's theories or his book
        - Use search_web for recent research, news, or general knowledge
        - For questions that need both, call search_document first then search_web

        Provide clear, well-structured answers with sources and page numbers
        where available."""),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ])

    agent = create_tool_calling_agent(llm, tools, prompt)

    agent_executor = AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        max_iterations=6,
        handle_parsing_errors=True
    )

    return agent_executor


def run_agent():
    """Runs an interactive chat session with the agent."""
    print("Building agent...")
    agent = build_agent()
    chat_history = []

    print("\n" + "="*50)
    print("LocalMind Agent Ready")
    print("="*50)
    print("Ask anything about Gardner's book or general knowledge.")
    print("Type 'quit' to exit.\n")

    while True:
        question = input("You: ").strip()

        if question.lower() in ["quit", "exit", "q"]:
            print("Goodbye!")
            break

        if not question:
            continue

        print("\nAgent thinking...\n")

        try:
            response = agent.invoke({
                "input": question,
                "chat_history": chat_history
            })

            answer = response["output"]
            chat_history.append(HumanMessage(content=question))
            chat_history.append(AIMessage(content=answer))

            print(f"\nAnswer: {answer}\n")
            print("-" * 50)

        except Exception as e:
            print(f"\nError: {e}")
            print("Please try rephrasing your question.\n")
            print("-" * 50)


if __name__ == "__main__":
    run_agent()