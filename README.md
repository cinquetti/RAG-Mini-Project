# RAG Mini Project

A hands-on Retrieval-Augmented Generation (RAG) project built with Python, LangChain, Ollama, and ChromaDB.

The goal of this project is to explore the main components of a RAG pipeline, understand how they work together, and experiment with different retrieval strategies and evaluation techniques using locally hosted language models.

## Overview

Retrieval-Augmented Generation (RAG) combines information retrieval with text generation.

Instead of relying exclusively on the knowledge encoded in a language model, a RAG system retrieves relevant information from an external knowledge base and provides it as context to the LLM.

This project implements a local RAG pipeline that:

1. Loads PDF documents.
2. Splits document content into smaller chunks.
3. Converts chunks into vector embeddings.
4. Stores embeddings and metadata in ChromaDB.
5. Retrieves relevant chunks based on user queries.
6. Uses a local LLM to generate context-grounded answers.

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| LangChain | RAG orchestration and components |
| Ollama | Local model inference |
| ChromaDB | Vector database |
| PyMuPDF | PDF text extraction |
| Jupyter Notebook | Experiments and development |

## Models

This project uses two separate models, each with a specific responsibility.

### Embedding Model

**`qwen3-embedding:0.6b`**

Used to convert document chunks and user queries into vector representations.

These embeddings allow ChromaDB to retrieve semantically relevant content through vector similarity search.

### Language Model

**`qwen3:4b`**

Used to generate natural language answers based on the retrieved document context.

The model runs locally through Ollama, without requiring an external LLM API.

### Downloading the Models

Install Ollama and download both models:

```bash
ollama pull qwen3-embedding:0.6b
ollama pull qwen3:4b
```

Make sure the Ollama service is running before executing the notebook.

## Project Structure

```text
rag-project/
├── data/
│   ├── documents/
│   │   └── RAG_Article.pdf
│   ├── chroma_db/
│   └── evaluation/
├── notebooks/
│   └── RAG_Project.ipynb
├── src/
│   ├── __init__.py
│   ├── document_loader.py
│   ├── text_splitter.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── retriever.py
│   └── rag_pipeline.py
├── results/
├── docker-compose.yml
├── .gitignore
└── README.md
```

## Getting Started

### Prerequisites

- Python
- Ollama
- Docker and Docker Compose (optional, for running ChromaDB as a server)

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/rag-mini-project.git
cd rag-mini-project
```

### 2. Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

Install the required packages:

```bash
pip install langchain langchain-core langchain-chroma langchain-ollama langchain-text-splitters pymupdf
```

### 4. Download the models

```bash
ollama pull qwen3-embedding:0.6b
ollama pull qwen3:4b
```

### 5. Add a PDF document

Place the PDF you want to process inside:

```text
data/documents/
```

The current experiments use `RAG_Article.pdf`.

### 6. Run the notebook

Open `notebooks/RAG_Project.ipynb` in Jupyter Notebook or VS Code and execute the cells.

## ChromaDB

The project supports two ChromaDB execution approaches.

### Embedded Mode (Current Implementation)

The current Python implementation uses ChromaDB locally through LangChain's `Chroma` integration.

The vector database is persisted in:

```text
data/chroma_db/
```

This approach does not require a separate ChromaDB server.

### Server Mode (Docker)

A Docker Compose configuration is also provided to run ChromaDB as an independent HTTP service.

Start the service:

```bash
docker compose up -d
```

ChromaDB will be available at:

```text
http://localhost:8000
```

Persistent server data is stored in:

```text
chroma_data/
```

To use this server from Python, the application must connect through an HTTP client rather than the current embedded `persist_directory` configuration.

## Experiments and Evaluation

The project explores different aspects of RAG performance.

### Retrieval Strategies

- Similarity Search
- Maximum Marginal Relevance (MMR)

### Retrieval Parameters

- Number of retrieved documents (`k`)
- Candidate pool size (`fetch_k`)
- MMR diversity parameter (`lambda_mult`)

### Evaluation Roadmap

Planned experiments include:

- Building a golden dataset with questions and reference answers.
- Comparing different chunk sizes and overlap configurations.
- Evaluating retrieval quality using Precision@K, Recall@K, Hit Rate@K, and MRR.
- Evaluating generated answers using faithfulness and answer relevance.
- Comparing RAG responses against direct LLM responses without retrieval.
- Measuring inference latency and resource consumption.

## Project Status

**In Development**

The basic RAG pipeline is implemented, including PDF ingestion, text splitting, embedding generation, vector storage, retrieval, and answer generation.

Current work focuses on retrieval experiments and building a more systematic evaluation process.

## Learning Objectives

This project is intended as a practical study of:

- Retrieval-Augmented Generation architectures.
- Text embeddings and semantic search.
- Vector databases.
- Chunking strategies.
- Retriever configurations and MMR.
- LLM integration with LangChain.
- RAG evaluation and performance analysis.

## License

This project is intended for educational and portfolio purposes.