import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_classic.agents import AgentExecutor, create_tool_calling_agent
from langchain.tools import tool
from retrieval.embedder import load_vector_store

load_dotenv()

# ── Load vector store once at module level ───────────────────────────────────
# Loading once here means every agent invocation reuses the same
# ChromaDB connection rather than opening a new one each time.
vector_store = load_vector_store("chroma_db")
retriever = vector_store.as_retriever(search_kwargs={"k": 8})


@tool
def search_document(query: str) -> str:
    """Search the uploaded documents in the knowledge base.
    Use this for questions about content, facts, theories, data,
    or any information that might be in the uploaded PDFs.
    Input should be a search query string."""
    docs = retriever.invoke(query)
    if not docs:
        return "No relevant information found in the uploaded documents."
    results = []
    for doc in docs:
        page = doc.metadata.get('page', 'unknown')
        source = doc.metadata.get('source', 'unknown')
        results.append(f"[Source: {source} | Page {page}]: {doc.page_content}")
    return "\n\n".join(results)


@tool
def search_web(query: str) -> str:
    """Search the internet for current information, recent news,
    new laws, regulations, recent events, or anything not in the
    uploaded documents. Use this for questions about what is
    happening now, latest developments, or current state of affairs.
    Input should be a short, specific search query."""
    try:
        from duckduckgo_search import DDGS
        with DDGS() as ddgs:
            results = list(ddgs.text(
                query,
                max_results=6,
                timelimit='y'  # limit to past year for recency
            ))
        if not results:
            return f"No web results found for: {query}. Try a different search query."
        formatted = []
        for r in results:
            formatted.append(
                f"Title: {r.get('title', 'No title')}\n"
                f"URL: {r.get('href', '')}\n"
                f"Summary: {r.get('body', 'No content')}"
            )
        return "\n\n---\n\n".join(formatted)
    except Exception as e:
        return f"Web search error: {str(e)}. Try rephrasing the query."


@tool
def search_web_news(query: str) -> str:
    """Search specifically for recent news articles about a topic.
    Use this when search_web doesn't return recent enough results,
    or when you specifically need news coverage of recent events,
    legislation, or policy changes.
    Input should be a short news-style search query."""
    try:
        from duckduckgo_search import DDGS
        with DDGS() as ddgs:
            results = list(ddgs.news(
                query,
                max_results=5,
                timelimit='m'  # past month for very recent news
            ))
        if not results:
            # Fall back to text search with no time limit
            with DDGS() as ddgs:
                results = list(ddgs.text(query, max_results=5))
            if not results:
                return f"No news found for: {query}"
        formatted = []
        for r in results:
            formatted.append(
                f"Title: {r.get('title', 'No title')}\n"
                f"Date: {r.get('date', 'Unknown date')}\n"
                f"Source: {r.get('source', r.get('href', ''))}\n"
                f"Summary: {r.get('body', r.get('excerpt', 'No content'))}"
            )
        return "\n\n---\n\n".join(formatted)
    except Exception as e:
        return f"News search error: {str(e)}"


def build_agent():
    """
    Builds a ReAct agent with three tools:
    1. search_document — searches uploaded PDFs via ChromaDB
    2. search_web — searches the internet for current information
    3. search_web_news — searches specifically for recent news

    Why three tools: Having separate web and news search tools
    gives the agent more precise control. For legislation queries
    the agent can try web search first, then fall back to news
    search if results are sparse or outdated.
    """

    llm = ChatGroq(
        model="meta-llama/llama-4-scout-17b-16e-instruct",
        api_key=os.getenv("GROQ_API_KEY"),
        temperature=0.1
    )

    tools = [search_document, search_web, search_web_news]

    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a precise research assistant with access to
three tools: document search, web search, and news search.

Tool selection rules:
- search_document: for any question about content in uploaded documents
- search_web: for current events, recent laws, regulations, statistics,
  or anything that may have changed recently
- search_web_news: for very recent news, legislation passed in the last
  few months, or when search_web returns outdated results

For questions that compare document content to current reality:
1. First call search_document to get what the document says
2. Then call search_web or search_web_news for current information
3. Synthesise both into a direct, well-structured answer

Answer rules:
- Be direct and specific — no vague preamble
- Cite page numbers from documents inline like (p.12)
- Cite web sources by organisation name or publication
- If web search returns no results, try search_web_news with
  a shorter, more specific query before giving up
- Never say "I couldn't find information" without trying
  at least two different search queries first"""),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ])

    agent = create_tool_calling_agent(llm, tools, prompt)

    agent_executor = AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        max_iterations=8,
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