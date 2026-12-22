from pathlib import Path

from rag_evals.chunk import Chunk, chunk_document
from rag_evals.embed import load_model
from rag_evals.eval import load_questions, mean_reciprocal_rank, recall_at_k
from rag_evals.load import load_documents
from rag_evals.retrieve import retrieve
from rag_evals.store import store_chunks


def main() -> None:
    documents = load_documents(Path("data"))
    model = load_model()
    eval_questions = load_questions(Path("eval/questions.json"))

    configs = [
        (500, 100),
        (1200, 200),
    ]
    for chunk_size, overlap in configs:
        all_chunks: list[Chunk] = []
        for name, text in documents:
            chunks = chunk_document(name, text, chunk_size=chunk_size, overlap=overlap)
            all_chunks.extend(chunks)

        texts = [chunk.text for chunk in all_chunks]
        vectors = model.encode(texts)
        collection = store_chunks(
            all_chunks,
            vectors,
            collection_name=f"chunks_{chunk_size}",
        )

        results: list[tuple[str, list[str]]] = []
        for item in eval_questions:
            hits = retrieve(collection, model, item["question"], k=3)
            sources = [metadata["source"] for _text, metadata, _distance in hits]
            results.append((item["expected_source"], sources))

        print(
            f"chunk_size={chunk_size} overlap={overlap} "
            f"chunks={len(all_chunks)} "
            f"recall@3={recall_at_k(results):.2f} "
            f"MRR={mean_reciprocal_rank(results):.2f}"
        )
