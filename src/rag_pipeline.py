
from operator import itemgetter

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import (
    RunnableLambda,
    RunnableParallel,
    RunnablePassthrough
)
from langchain_core.retrievers import BaseRetriever
from langchain_ollama import ChatOllama


DEFAULT_MODEL = "qwen3:4b"


def format_docs(docs: list[Document]) -> str:
    """
    Format retrieved documents into a single context string.
    """
    return "\n\n".join(
        f"[Page {doc.metadata.get('page_label', 'unknown')}]\n"
        f"{doc.page_content}"
        for doc in docs
    )


def create_rag_chain(
    retriever: BaseRetriever,
    model: str = DEFAULT_MODEL,
    temperature: float = 0.0
):
    """
    Create a RAG chain using document retrieval and an LLM.
    """
    if not model:
        raise ValueError("The model name cannot be empty.")

    llm = ChatOllama(
        model=model,
        temperature=temperature
    )

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """You are an assistant answering questions about a document.

Use only the information provided in the context.
If the context does not contain enough information to answer,
clearly state that you do not have enough information.
Do not invent facts.

When useful, mention the page numbers supporting your answer."""
        ),
        (
            "human",
            "Context:\n{context}\n\nQuestion:\n{question}"
        )
    ])

    retrieval = RunnableParallel({
        "question": RunnableLambda(itemgetter("question")),
        "source_documents": (
            RunnableLambda(itemgetter("question")) | retriever
        )
    })

    chain = (
        retrieval
        | RunnablePassthrough.assign(
            context=RunnableLambda(
                lambda x: format_docs(x["source_documents"])
            )
        )
        | RunnablePassthrough.assign(
            answer=prompt | llm | StrOutputParser()
        )
    )

    return chain
