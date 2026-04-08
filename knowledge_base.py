"""
Knowledge Base module for Debales AI Chatbot.
Builds and manages a FAISS vector store from scraped Debales AI content.
"""

import os
import json
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from config import (
    GEMINI_API_KEY,
    EMBEDDING_MODEL,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    TOP_K_RESULTS,
    SCRAPED_DATA_PATH,
    VECTORSTORE_PATH,
)


def load_documents_from_json(json_path: str = SCRAPED_DATA_PATH) -> list[Document]:
    """
    Load scraped data from JSON and convert to LangChain Documents.
    Each section becomes a separate document with metadata.
    """
    with open(json_path, "r", encoding="utf-8") as f:
        pages = json.load(f)

    documents = []

    for page in pages:
        url = page.get("url", "")
        title = page.get("title", "")

        # Add page description as a document
        if page.get("description"):
            documents.append(
                Document(
                    page_content=f"{title}\n{page['description']}",
                    metadata={"source": url, "title": title, "type": "description"},
                )
            )

        # Add each section as a document
        for section in page.get("sections", []):
            heading = section.get("heading", "")
            content = section.get("content", "")
            if content:
                documents.append(
                    Document(
                        page_content=f"{heading}\n{content}",
                        metadata={
                            "source": url,
                            "title": title,
                            "section": heading,
                            "type": "section",
                        },
                    )
                )

        # Add full page content as a document (for broad retrieval)
        if page.get("content") and len(page["content"]) > 100:
            documents.append(
                Document(
                    page_content=page["content"][:3000],  # Limit length
                    metadata={"source": url, "title": title, "type": "full_page"},
                )
            )

    return documents


def build_vectorstore(documents: list[Document]) -> FAISS:
    """
    Split documents into chunks and build a FAISS vector store.
    """
    # Split documents into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = text_splitter.split_documents(documents)
    print(f"📄 Split into {len(chunks)} chunks")

    # Create embeddings and vector store
    embeddings = GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        google_api_key=GEMINI_API_KEY,
    )

    vectorstore = FAISS.from_documents(chunks, embeddings)
    print(f"🧠 Built FAISS vector store with {len(chunks)} vectors")

    return vectorstore


def save_vectorstore(vectorstore: FAISS, path: str = VECTORSTORE_PATH):
    """Save FAISS vector store to disk."""
    vectorstore.save_local(path)
    print(f"💾 Saved vector store to {path}")


def load_vectorstore(path: str = VECTORSTORE_PATH) -> FAISS:
    """Load FAISS vector store from disk."""
    embeddings = GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        google_api_key=GEMINI_API_KEY,
    )
    return FAISS.load_local(path, embeddings, allow_dangerous_deserialization=True)


def get_vectorstore() -> FAISS:
    """
    Get the FAISS vector store. Load from disk if available,
    otherwise build from scraped data.
    """
    if os.path.exists(VECTORSTORE_PATH):
        print("📂 Loading existing vector store...")
        return load_vectorstore()

    print("🔨 Building new vector store from scraped data...")
    documents = load_documents_from_json()
    print(f"📚 Loaded {len(documents)} documents")
    vectorstore = build_vectorstore(documents)
    save_vectorstore(vectorstore)
    return vectorstore


def retrieve(query: str, vectorstore: FAISS = None, k: int = TOP_K_RESULTS) -> list[Document]:
    """
    Retrieve relevant documents for a query.

    Args:
        query: The search query
        vectorstore: FAISS vector store (loads default if not provided)
        k: Number of results to return

    Returns:
        List of relevant Document objects
    """
    if vectorstore is None:
        vectorstore = get_vectorstore()

    results = vectorstore.similarity_search(query, k=k)
    return results


if __name__ == "__main__":
    # Build vector store from scraped data
    from config import validate_config

    validate_config()

    print("Building knowledge base...")
    documents = load_documents_from_json()
    print(f"Loaded {len(documents)} documents")

    vectorstore = build_vectorstore(documents)
    save_vectorstore(vectorstore)

    # Test retrieval
    test_query = "What does Debales AI do?"
    results = retrieve(test_query, vectorstore)
    print(f"\n🔍 Test query: '{test_query}'")
    print(f"   Found {len(results)} results:")
    for i, doc in enumerate(results):
        print(f"   {i+1}. [{doc.metadata.get('source', 'N/A')}]")
        print(f"      {doc.page_content[:120]}...")
