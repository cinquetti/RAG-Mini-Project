from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_documents(
    documents: list[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 150
) -> list[Document]:
    """
    Split documents into smaller chunks while preserving metadata.

    Args:
        documents: Documents returned by the document loader.
        chunk_size: Maximum chunk size in characters.
        chunk_overlap: Number of overlapping characters between chunks.

    Returns:
        A list of chunked Document objects.
    """
    if not documents:
        raise ValueError("The documents list cannot be empty.")

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")

    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative.")

    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len
    )

    chunks = text_splitter.split_documents(documents)

    if not chunks:
        raise ValueError("No chunks were generated from the documents.")

    return chunks


def get_chunk_stats(chunks: list[Document]) -> dict:
    """
    Calculate basic statistics about the generated chunks.

    Args:
        chunks: List of chunked Document objects.

    Returns:
        Dictionary containing chunk statistics.
    """
    if not chunks:
        raise ValueError("The chunks list cannot be empty.")

    chunk_sizes = [len(chunk.page_content) for chunk in chunks]

    return {
        "total_chunks": len(chunks),
        "min_chunk_size": min(chunk_sizes),
        "max_chunk_size": max(chunk_sizes),
        "average_chunk_size": round(
            sum(chunk_sizes) / len(chunk_sizes), 2
        ),
        "total_characters": sum(chunk_sizes)
    }

