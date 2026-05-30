from rag_vs_ft_benchmark.data.synthetic import generate_synthetic_domain_dataset
from rag_vs_ft_benchmark.retrieval.embeddings import HashingEmbedder
from rag_vs_ft_benchmark.retrieval.rag_pipeline import RagPipeline
from rag_vs_ft_benchmark.retrieval.vector_store import LocalVectorStore


def test_local_vector_store_returns_ranked_hits():
    rows = generate_synthetic_domain_dataset(20, seed=3)
    store = LocalVectorStore(HashingEmbedder(dimensions=128))
    store.build(rows)
    hits = store.search(rows[0].question, top_k=3)
    assert len(hits) == 3
    assert [hit.rank for hit in hits] == [1, 2, 3]


def test_rag_pipeline_outputs_cited_prediction():
    rows = generate_synthetic_domain_dataset(20, seed=3)
    store = LocalVectorStore(HashingEmbedder(dimensions=128))
    store.build(rows[:10])
    prediction = RagPipeline(store, top_k=2).predict(rows[10])
    assert prediction.example_id == rows[10].id
    assert "source:" in prediction.prediction
    assert len(prediction.retrieved) == 2
