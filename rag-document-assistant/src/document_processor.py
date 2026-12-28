"""PDF text extraction and chunking for the document assistant."""

from io import BytesIO

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from pypdf.errors import PdfReadError


def process_pdf(
    file_bytes: bytes,
    file_name: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[Document]:
    """Extract a PDF's page text and return overlapping, page-attributed chunks."""
    if not file_bytes:
        raise ValueError(f"{file_name or 'The uploaded file'} is empty.")
    if chunk_size <= 0 or chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("Chunk size must be positive and overlap must be smaller than it.")

    try:
        reader = PdfReader(BytesIO(file_bytes))
    except (PdfReadError, EOFError) as exc:
        raise ValueError(f"Could not read '{file_name}' as a valid PDF.") from exc

    if reader.is_encrypted:
        raise ValueError(f"'{file_name}' is password-protected and cannot be processed.")

    pages: list[Document] = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append(
                Document(
                    page_content=text,
                    metadata={"source": file_name, "page": page_number},
                )
            )

    if not pages:
        raise ValueError(f"No extractable text was found in '{file_name}'.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(pages)
    if not chunks:
        raise ValueError(f"No text chunks could be created from '{file_name}'.")

    return chunks
