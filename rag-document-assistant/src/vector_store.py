"""FAISS index creation and semantic search."""

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings


def create_vector_store(
    documents: list[Document],
    embeddings: Embeddings,
) -> FAISS:
    """Embed document chunks and keep their FAISS index in memory."""
    if not documents:
        raise ValueError("At least one document chunk is required to build the index.")

    return FAISS.from_documents(documents, embeddings)


def search_similar_chunks(
    vector_store: FAISS,
    question: str,
    result_count: int = 4,
) -> list[Document]:
    """Return the most relevant chunks for a non-empty question."""
    if not question.strip():
        raise ValueError("Enter a question before searching the document index.")
    if result_count <= 0:
        raise ValueError("Result count must be greater than zero.")

    return vector_store.similarity_search(question, k=result_count)
