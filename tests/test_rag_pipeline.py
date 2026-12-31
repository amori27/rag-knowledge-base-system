from src.rag_pipeline import RAGPipeline, create_rag_pipeline
from src.vector_store import VectorStore

DOCS = [
    {
        "id": "rag",
        "text": "Retrieval-augmented generation grounds language models in your data.",
    },
    {"id": "vec", "text": "Vector search finds similar chunks using embeddings."},
    {"id": "cook", "text": "Bake the bread at 220 degrees for thirty minutes."},
]


def test_memory_store_returns_nearest_first():
    store = VectorStore(embedding_dim=2, store_type="memory")
    store.add_vector([0.0, 0.0], {"text": "origin"})
    store.add_vector([5.0, 5.0], {"text": "far"})
    store.add_vector([1.0, 0.0], {"text": "near"})

    results = store.search([0.9, 0.1], k=2)
    assert [r["text"] for r in results] == ["near", "origin"]
    assert results[0]["score"] > results[1]["score"]
    assert store.search([0.0, 0.0], k=10)[-1]["text"] == "far"


def test_empty_memory_store():
    assert VectorStore(embedding_dim=2, store_type="memory").search([0.0, 0.0]) == []


def test_pipeline_retrieves_relevant_document():
    pipeline = RAGPipeline()
    pipeline.add_documents(DOCS)

    hits = pipeline.retrieve("how do embeddings help vector search?", k=2)
    assert hits[0]["metadata"]["doc_id"] == "vec"
    assert len(hits) == 2

    result = pipeline.query("bread baking temperature", k=1)
    assert result["num_sources"] == 1
    assert result["sources"][0]["metadata"]["doc_id"] == "cook"
    assert "220 degrees" in result["answer"]


def test_create_rag_pipeline():
    assert isinstance(create_rag_pipeline(), RAGPipeline)
