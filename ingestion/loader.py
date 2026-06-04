import os
from langchain_community.document_loaders import PyMuPDFLoader

def load_documents(data_folder: str) -> list:
    """
    Reads all PDF files from the data folder and returns
    them as a list of LangChain Document objects.
    """
    documents = []

    # Loop through every file in the data folder
    for filename in os.listdir(data_folder):

        # Only process PDF files
        if filename.endswith(".pdf"):
            file_path = os.path.join(data_folder, filename)
            print(f"Loading: {filename}")

            # PyMuPDFLoader extracts text from each page
            loader = PyMuPDFLoader(file_path)
            docs = loader.load()

            documents.extend(docs)
            print(f"  → {len(docs)} pages loaded")

    print(f"\nTotal pages loaded: {len(documents)}")
    return documents


# Test the loader when this file is run directly
if __name__ == "__main__":
    docs = load_documents("data")

    # Show a preview of the first page
    if docs:
        print("\n--- First page preview ---")
        print(docs[0].page_content[:500])
        print("\n--- Metadata ---")
        print(docs[0].metadata)