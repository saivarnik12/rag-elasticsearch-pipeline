# RAG Pipeline with Elasticsearch as a Vector Database

> 📝 This repository accompanies the blog post: [Building a Simple RAG Pipeline with Elasticsearch as a Vector Database](https://dev.to/saivarnik/building-a-simple-rag-pipeline-with-elasticsearch-as-a-vector-database-a-practical-guide-with-1co2)
>
> *Written for Elastic Blogathon 2026 — Vectorized Thinking*

![Architecture](assets/architecture-diagram.png)

## Overview

A production-grade RAG (Retrieval-Augmented Generation) pipeline using:
- **Elasticsearch 8.x** as the vector store (hybrid kNN + BM25 retrieval)
- **OpenAI text-embedding-3-small** for embeddings
- **GPT-4o** for answer generation
- **Reciprocal Rank Fusion (RRF)** for hybrid retrieval scoring

## Results

| Retrieval Mode | Precision@5 | Latency (p95) |
|---|---|---|
| Pure BM25 | 72% | < 10ms |
| Pure kNN | 81% | 45–80ms |
| Hybrid (RRF) | 89% | 50–90ms |
| Hybrid + Reranker | **93%** | 120–160ms |

## Project Structure

```
rag-elasticsearch-pipeline/
├── README.md
├── requirements.txt
├── config.py                  # Configuration & API keys
├── indexing/
│   ├── create_index.py        # Elasticsearch index mapping
│   ├── chunker.py             # Document chunking strategy
│   └── embedder.py            # Batch embedding & indexing
├── retrieval/
│   ├── hybrid_search.py       # Hybrid kNN + BM25 with RRF
│   └── reranker.py            # Cross-encoder reranking
├── generation/
│   └── generate_answer.py     # GPT-4o answer generation
├── pipeline.py                # End-to-end RAG pipeline
└── assets/
    └── architecture-diagram.png
```

## Setup

### Prerequisites
- Python 3.9+
- Elasticsearch 8.x (local or Elastic Cloud)
- OpenAI API key

### Installation

```bash
git clone https://github.com/saivarnik/rag-elasticsearch-pipeline
cd rag-elasticsearch-pipeline
pip install -r requirements.txt
```

### Configuration

Edit `config.py` with your credentials:

```python
ELASTICSEARCH_URL = "https://localhost:9200"
ELASTICSEARCH_API_KEY = "your-api-key"
OPENAI_API_KEY = "your-openai-key"
INDEX_NAME = "legal-docs"
```

### Run the Pipeline

```bash
# Step 1: Create the index
python indexing/create_index.py

# Step 2: Index your documents
python indexing/embedder.py --docs-path ./data/

# Step 3: Run the RAG pipeline
python pipeline.py --query "What are the termination clauses in the NDA?"
```

## Key Design Decisions

- **Cosine similarity** over dot product — more robust when switching embedding providers
- **512 token chunks** with 50 token overlap — sentence-boundary aware splitting
- **num_candidates=100** for k=5 — 20:1 ratio for optimal HNSW recall
- **int8_hnsw quantization** — 75% memory reduction with <2% recall loss
- **temperature=0.1** — deterministic enough for RAG, natural enough for readability

## Author

**Sai Varnik Kammari**
- Blog: [saivarnik.hashnode.dev](https://saivarnik.hashnode.dev)
- Dev.to: [dev.to/saivarnik](https://dev.to/saivarnik)

---
*This project was submitted as part of the Elastic Blogathon 2026*
