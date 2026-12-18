
from pathlib import Path

import pymupdf
from langchain_core.documents import Document


def load_pdf(pdf_path: str | Path) -> list[Document]:
    """
    Load a PDF file and return its content as LangChain Documents.

    Args:
        pdf_path: Path to the PDF file.

    Returns:
        A list of Document objects, usually one per page.
    """
    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    if not pdf_path.is_file():
        raise ValueError(f"The provided path is not a file: {pdf_path}")

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a PDF file, received: {pdf_path.suffix}")

    documents = []

    with pymupdf.open(pdf_path) as pdf:
        total_pages = len(pdf)

        for page_number, page in enumerate(pdf):
            text = page.get_text("text")

            if not text.strip():
                continue

            metadata = {
                "source": str(pdf_path),
                "page": page_number,
                "page_label": str(page_number + 1),
                "total_pages": total_pages
            }

            documents.append(
                Document(
                    page_content=text,
                    metadata=metadata
                )
            )

    if not documents:
        raise ValueError(f"No content could be extracted from: {pdf_path}")

    return documents
