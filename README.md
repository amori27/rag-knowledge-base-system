# RAG Knowledge Base System

A small RAG (Retrieval-Augmented Generation) pipeline in pure Python: document chunking, local hashed embeddings, vector storage and retrieval. NumPy is the only runtime dependency; FAISS can be used as the index when `faiss-cpu` is installed.

---

## Architecture

```
┌────────────────┐    ┌──────────────────┐    ┌─────────────────┐    ┌──────────────┐
│  Documents     │──▶ │ DocumentProcessor│──▶ │ EmbeddingGener. │──▶ │ VectorStore  │
│  (text/files)  │    │  (chunking)      │    │ (text → vec)    │    │ (NumPy/FAISS) │
└────────────────┘    └──────────────────┘    └──────────────────┘    └──────────────┘
                                                                              │
                                                                              ▼
                                                                  ┌──────────────────┐
                                                                  │  RAGPipeline     │
                                                                  │  retrieve + QA   │
                                                                  └──────────────────┘
```

---

## Quick Start

```python
from src.document import DocumentProcessor
from src.embedding import EmbeddingGenerator
from src.vector_store import VectorStore
from src.rag_pipeline import RAGPipeline

# 1. Build a pipeline
pipeline = RAGPipeline(
    vector_store_type="memory",  # or "faiss" (requires faiss-cpu)
)

# 2. Add documents
docs = [
    {"id": "doc1", "text": "Retrieval-augmented generation grounds LLMs in your data."},
    {"id": "doc2", "text": "Vector search finds semantically similar chunks via embeddings."},
]
pipeline.add_documents(docs)

# 3. Query
hits = pipeline.retrieve("How does RAG reduce hallucination?", k=3)
for h in hits:
    print(f"[{h['score']:.3f}] {h['text']}")

answer = pipeline.query("What is vector search?", k=1)["answer"]
```

---

## Modules

| Module | Purpose |
|---|---|
| `document.DocumentProcessor` | Splits text into overlapping chunks (`chunk_size`, `chunk_overlap`) |
| `embedding.EmbeddingGenerator` | Hashed unigram/bigram embeddings, unit length, no API needed |
| `vector_store.VectorStore` | NumPy or FAISS L2 index; add/search/save with metadata |
| `rag_pipeline.RAGPipeline` | Glue class: `add_documents`, `retrieve`, full QA flow |

---

## Configuration

| Knob | Default | Effect |
|---|---|---|
| `chunk_size` | 1000 | Characters per chunk |
| `chunk_overlap` | 200 | Overlap between adjacent chunks |
| `dim` | 384 | Embedding dimension |
| `vector_store_type` | `memory` | `memory` (NumPy) or `faiss` |
| `k` | 5 | Top-k chunks returned per query |

---

## Project Structure

```
rag-knowledge-base-system/
├── src/
│   ├── __init__.py
│   ├── document.py
│   ├── embedding.py
│   ├── vector_store.py
│   └── rag_pipeline.py
├── tests/
│   ├── __init__.py
│   └── test_example.py
├── docs/
│   └── index.md
├── .github/
│   ├── workflows/
│   │   └── ci.yml
│   ├── ISSUE_TEMPLATE/
│   │   ├── bug_report.md
│   │   └── feature_request.md
│   └── PULL_REQUEST_TEMPLATE.md
├── .env.example
├── .gitignore
├── CHANGELOG.md
├── CODE_OF_CONDUCT.md
├── CONTRIBUTING.md
├── LICENSE
├── README.md
├── requirements.txt
└── SECURITY.md
```

---

## License

MIT — see [LICENSE](LICENSE).
