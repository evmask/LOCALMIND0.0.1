import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage

# Load your API key from the .env file
load_dotenv()

# Connect to Groq's API using your key
llm = ChatGroq(
    model="llama-3.1-8b-instant",
    api_key=os.getenv("GROQ_API_KEY")
)

# Test prompt — verifies the full Python → Groq → model loop
response = llm.invoke([
    HumanMessage(content="Explain what RAG (Retrieval Augmented Generation) is in 2 sentences.")
])

print("=" * 50)
print("Model response:")
print("=" * 50)
print(response.content)