from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_chroma import Chroma


DEFAULT_COLLECTION_NAME = "article_collection"


def create_vector_store(
    chunks: list[Document],
    embeddings: Embeddings,
    persist_directory: str | Path,
    collection_name: str = DEFAULT_COLLECTION_NAME
) -> Chroma:
    """
    Create a Chroma vector store from document chunks.

    Args:
        chunks: Documents to be indexed.
        embeddings: Embedding model used to vectorize the chunks.
        persist_directory: Directory where ChromaDB will persist its data.
        collection_name: Name of the Chroma collection.

    Returns:
        Initialized Chroma vector store.
    """
    if not chunks:
        raise ValueError("The chunks list cannot be empty.")

    if not collection_name:
        raise ValueError("The collection name cannot be empty.")

    persist_directory = Path(persist_directory)
    persist_directory.mkdir(parents=True, exist_ok=True)

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=collection_name,
        persist_directory=str(persist_directory)
    )

    return vectorstore


def load_vector_store(
    embeddings: Embeddings,
    persist_directory: str | Path,
    collection_name: str = DEFAULT_COLLECTION_NAME
) -> Chroma:
    """
    Load an existing Chroma vector store from disk.

    Args:
        embeddings: Embedding model used for future queries.
        persist_directory: Directory containing the Chroma database.
        collection_name: Name of the existing Chroma collection.

    Returns:
        Loaded Chroma vector store.
    """
    persist_directory = Path(persist_directory)

    if not persist_directory.exists():
        raise FileNotFoundError(
            f"Chroma database directory not found: {persist_directory}"
        )

    vectorstore = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=str(persist_directory)
    )

    return vectorstore

