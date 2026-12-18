from langchain_ollama import OllamaEmbeddings


DEFAULT_MODEL = "qwen3-embedding:0.6b"
DEFAULT_BASE_URL = "http://localhost:11434"


def get_embeddings(
    model: str = DEFAULT_MODEL,
    base_url: str = DEFAULT_BASE_URL
) -> OllamaEmbeddings:
    """
    Initialize the Ollama embedding model.

    Args:
        model: Name of the embedding model available in Ollama.
        base_url: Ollama server URL.

    Returns:
        Configured OllamaEmbeddings instance.
    """
    if not model:
        raise ValueError("The embedding model name cannot be empty.")

    return OllamaEmbeddings(
        model=model,
        base_url=base_url
    )


def test_embeddings(
    embeddings: OllamaEmbeddings,
    text: str
) -> list[float]:
    """
    Generate an embedding vector for a single text.

    Args:
        embeddings: Configured embedding model.
        text: Text to convert into a vector.

    Returns:
        A list of floating-point values representing the embedding.
    """
    if not text or not text.strip():
        raise ValueError("The input text cannot be empty.")

    vector = embeddings.embed_query(text)

    if not vector:
        raise ValueError("The embedding model returned an empty vector.")

    return vector

