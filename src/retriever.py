
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever


def get_retriever(
    vectorstore: Chroma,
    search_type: str = "similarity",
    search_kwargs: dict | None = None
) -> BaseRetriever:
    """
    Create a retriever from an existing vector store.

    Args:
        vectorstore: Existing Chroma vector store.
        search_type: Retrieval strategy.
        search_kwargs: Additional search parameters.

    Returns:
        Configured LangChain retriever.
    """
    if search_kwargs is None:
        search_kwargs = {"k": 3}

    return vectorstore.as_retriever(
        search_type=search_type,
        search_kwargs=search_kwargs
    )


def retrieve_documents(
    retriever: BaseRetriever,
    query: str
) -> list[Document]:
    """
    Retrieve relevant documents for a given query.

    Args:
        retriever: Configured retriever.
        query: User question or search query.

    Returns:
        List of relevant Document objects.
    """
    if not query or not query.strip():
        raise ValueError("The query cannot be empty.")

    return retriever.invoke(query)


def similarity_search(
    vectorstore: Chroma,
    query: str,
    k: int = 3
) -> list[Document]:
    """
    Perform a similarity search directly on the vector store.

    Args:
        vectorstore: Existing Chroma vector store.
        query: Search query.
        k: Number of documents to retrieve.

    Returns:
        List of the most similar documents.
    """
    if not query or not query.strip():
        raise ValueError("The query cannot be empty.")

    if k <= 0:
        raise ValueError("k must be greater than zero.")

    return vectorstore.similarity_search(
        query=query,
        k=k
    )


def similarity_search_with_scores(
    vectorstore: Chroma,
    query: str,
    k: int = 3
) -> list[tuple[Document, float]]:
    """
    Perform similarity search and return distance scores.

    Args:
        vectorstore: Existing Chroma vector store.
        query: Search query.
        k: Number of documents to retrieve.

    Returns:
        List of (Document, distance) tuples.
    """
    if not query or not query.strip():
        raise ValueError("The query cannot be empty.")

    if k <= 0:
        raise ValueError("k must be greater than zero.")

    return vectorstore.similarity_search_with_score(
        query=query,
        k=k
    )
