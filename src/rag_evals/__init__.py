from pathlib import Path

from rag_evals.chunk import Chunk, chunk_document
from rag_evals.embed import load_model
from rag_evals.eval import load_questions, mean_reciprocal_rank, recall_at_k
from rag_evals.generate import build_prompt, format_citations, generate
from rag_evals.load import load_documents
from rag_evals.retrieve import retrieve
from rag_evals.store import store_chunks
from rag_evals.telemetry import setup_tracing


def ask(collection, model, tracer, question: str, k: int = 3) -> str:
    with tracer.start_as_current_span("rag.ask") as ask_span:
        ask_span.set_attribute("rag.question", question)
        ask_span.set_attribute("rag.top_k", k)

        with tracer.start_as_current_span("rag.retrieve") as retrieve_span:
            hits = retrieve(collection, model, question, k=k)
            sources = [
                f"{metadata['source']}#{metadata['index']}"
                for _text, metadata, _distance in hits
            ]
            retrieve_span.set_attribute("rag.hits_count", len(hits))
            retrieve_span.set_attribute("rag.sources", sources)
            retrieve_span.set_attribute(
                "rag.top_distance", round(hits[0][2], 3) if hits else -1.0
            )

        with tracer.start_as_current_span("rag.generate") as generate_span:
            prompt = build_prompt(question, hits)
            answer = generate(prompt)
            generate_span.set_attribute("rag.prompt_chars", len(prompt))
            generate_span.set_attribute("rag.answer_chars", len(answer))

        return f"{answer}\n{format_citations(hits)}"


def main() -> None:
    documents = load_documents(Path("data"))
    model = load_model()
    eval_questions = load_questions(Path("eval/questions.json"))

    configs = [
        (500, 100),
        (1200, 200),
    ]
    collection_500 = None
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
        if chunk_size == 500:
            collection_500 = collection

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

    tracer = setup_tracing()
    print("\n--- Traced question ---")
    print(
        ask(
            collection_500,
            model,
            tracer,
            "Which request does a client send to invoke a tool?",
        )
    )
