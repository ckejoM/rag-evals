from pathlib import Path

from rag_evals.chunk import Chunk, chunk_document
from rag_evals.embed import load_model
from rag_evals.eval import load_questions, mean_reciprocal_rank, recall_at_k
from rag_evals.generate import build_prompt, format_citations, generate
from rag_evals.load import load_documents
from rag_evals.retrieve import retrieve
from rag_evals.store import store_chunks


def main() -> None:
    documents = load_documents(Path("data"))
    all_chunks: list[Chunk] = []
    for name, text in documents:
        chunks = chunk_document(name, text, chunk_size=500, overlap=100)
        all_chunks.extend(chunks)

    model = load_model()
    texts = [chunk.text for chunk in all_chunks]
    vectors = model.encode(texts)
    collection = store_chunks(all_chunks, vectors)

    # questions = [
    #     "How do tools work?",
    #     "What is the best recipe for pizza?",
    # ]
    # for question in questions:
    #     hits = retrieve(collection, model, question, k=3)
    #     print(f"\nQuestion: {question}")
    #     for _text, metadata, distance in hits:
    #         print(f"  {metadata['source']} #{metadata['index']} distance={distance:.3f}")
    #     print(generate(build_prompt(question, hits)))
    #     print(format_citations(hits))

    eval_questions = load_questions(Path("eval/questions.json"))
    results: list[tuple[str, list[str]]] = []
    for item in eval_questions:
        hits = retrieve(collection, model, item["question"], k=3)
        sources = [metadata["source"] for _text, metadata, _distance in hits]
        results.append((item["expected_source"], sources))

    print(f"\nEval questions: {len(eval_questions)}")
    print(f"recall@3: {recall_at_k(results):.2f}")
    print(f"MRR: {mean_reciprocal_rank(results):.2f}")
