
"""Streamlit interface for the Intelligent Document Assistant."""

import streamlit as st
from langchain_core.documents import Document

from config import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_MODEL,
    DEFAULT_RETRIEVAL_K,
    LLM_PROVIDER,
)

from src.document_processor import process_pdf
from src.embeddings import load_embeddings
from src.rag_pipeline import answer_question
from src.vector_store import create_vector_store


st.set_page_config(
    page_title="Intelligent Document Assistant",
    page_icon="📚",
    layout="wide",
)


def reset_conversation() -> None:
    """Clear the active document index and conversation."""
    for key in ("vector_store", "history", "document_names", "chunk_count"):
        st.session_state.pop(key, None)

    st.session_state.upload_widget_version = (
        st.session_state.get("upload_widget_version", 0) + 1
    )


def display_sources(sources: list[Document]) -> None:
    """Display retrieved document evidence."""
    with st.expander(f"Retrieved source excerpts ({len(sources)})"):
        for index, document in enumerate(sources, start=1):
            source = document.metadata.get("source", "Unknown file")
            page = document.metadata.get("page", "Unknown")

            st.markdown(f"**{index}. {source} — page {page}**")
            st.caption(document.page_content)

            if index < len(sources):
                st.divider()


# --------------------------------------------------
# Application header
# --------------------------------------------------

st.title("📚 Intelligent Document Assistant")

st.markdown(
    """
    Upload PDF documents and ask questions about their contents.
    This application uses Retrieval-Augmented Generation (RAG)
    to retrieve relevant document information and generate
    context-aware answers.
    """
)

if LLM_PROVIDER == "groq":
    st.info("☁️ Cloud inference enabled: Groq-hosted language model.")
elif LLM_PROVIDER == "ollama":
    st.info("💻 Local inference enabled: Ollama language model.")
else:
    st.error(f"Unsupported LLM provider: {LLM_PROVIDER}")
    st.stop()


# --------------------------------------------------
# Sidebar settings
# --------------------------------------------------

with st.sidebar:
    st.header("Settings")

    model_label = (
        "Groq model" if LLM_PROVIDER == "groq" else "Ollama model"
    )

    model_name = st.text_input(
        model_label,
        value=DEFAULT_MODEL,
    )

    chunk_size = st.number_input(
        "Chunk size (characters)",
        min_value=200,
        max_value=3000,
        value=DEFAULT_CHUNK_SIZE,
        step=100,
    )

    chunk_overlap = st.number_input(
        "Chunk overlap (characters)",
        min_value=0,
        max_value=int(chunk_size) - 1,
        value=min(DEFAULT_CHUNK_OVERLAP, int(chunk_size) - 1),
        step=25,
    )

    result_count = st.slider(
        "Source chunks per answer",
        min_value=1,
        max_value=10,
        value=DEFAULT_RETRIEVAL_K,
    )

    st.divider()

    st.caption(f"Active provider: {LLM_PROVIDER.upper()}")

    st.button(
        "Clear conversation and documents",
        on_click=reset_conversation,
        use_container_width=True,
    )


# --------------------------------------------------
# PDF upload and processing
# --------------------------------------------------

st.header("1. Upload documents")

upload_version = st.session_state.get("upload_widget_version", 0)

uploaded_files = st.file_uploader(
    "Select one or more PDF files",
    type=["pdf"],
    accept_multiple_files=True,
    key=f"pdf_uploader_{upload_version}",
)

if st.button(
    "Process PDFs",
    type="primary",
    disabled=not uploaded_files,
):

    chunks: list[Document] = []

    try:
        for uploaded_file in uploaded_files:
            chunks.extend(
                process_pdf(
                    uploaded_file.getvalue(),
                    uploaded_file.name,
                    chunk_size=int(chunk_size),
                    chunk_overlap=int(chunk_overlap),
                )
            )

        if not chunks:
            st.error("No readable text was found in the uploaded PDFs.")
        else:
            with st.spinner(
                "Loading embedding model and building FAISS index..."
            ):
                embeddings = load_embeddings()
                index = create_vector_store(chunks, embeddings)

            st.session_state.vector_store = index
            st.session_state.history = []
            st.session_state.document_names = [
                file.name for file in uploaded_files
            ]
            st.session_state.chunk_count = len(chunks)

            st.success("Documents processed successfully!")

    except (ValueError, OSError, RuntimeError) as exc:
        st.error(f"Could not process the PDFs: {exc}")


# --------------------------------------------------
# Document processing status
# --------------------------------------------------

if st.session_state.get("vector_store") is not None:

    names = ", ".join(st.session_state.document_names)

    st.success(
        f"Ready: {names} — "
        f"{st.session_state.chunk_count} text chunks indexed."
    )

else:
    st.caption(
        "Upload PDFs and select Process PDFs to build the search index."
    )


# --------------------------------------------------
# Question answering
# --------------------------------------------------

st.header("2. Ask questions")

if st.session_state.get("vector_store") is None:

    st.caption(
        "The chat input will become available after processing documents."
    )

else:

    # Display previous conversation
    for turn in st.session_state.get("history", []):

        with st.chat_message("user"):
            st.markdown(turn["question"])

        with st.chat_message("assistant"):
            st.markdown(turn["answer"])
            display_sources(turn["sources"])

    question = st.chat_input(
        "Ask a question about your uploaded documents"
    )

    if question:

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            try:
                with st.spinner(
                    f"Searching documents and asking {model_name}..."
                ):

                    response = answer_question(
                        question,
                        st.session_state.vector_store,
                        model_name=model_name,
                        result_count=result_count,
                    )

                st.markdown(response.answer)

                display_sources(response.sources)

                st.session_state.history.append(
                    {
                        "question": question,
                        "answer": response.answer,
                        "sources": response.sources,
                    }
                )

            except (ValueError, RuntimeError, OSError) as exc:
                st.error(
                    f"Could not generate an answer: {exc}"
                )

            except ConnectionError as exc:
                st.error(
                    "Could not connect to the selected language "
                    f"model provider: {exc}"
                )
