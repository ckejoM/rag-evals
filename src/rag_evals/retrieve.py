import chromadb
from sentence_transformers import SentenceTransformer

def retrieve(
    collection: chromadb.Collection,
    model: SentenceTransformer,
    question: str,
    k: int = 3
) -> list[tuple[str, dict, float]]:
    question_vector = model.encode(question)
    results = collection.query(
        query_embeddings=[question_vector.tolist()],
        n_results=k,
    )
    hits: list[tuple[str, dict, float]] = []
    for text, metadata, distance in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        hits.append((text, metadata, distance))
    return hits