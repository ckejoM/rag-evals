from pathlib import Path

from rag_evals.chunk import Chunk, chunk_document
from rag_evals.load import load_documents
from rag_evals.embed import load_model
from rag_evals.store import store_chunks
from rag_evals.retrieve import retrieve
from rag_evals.generate import format_citations, generate, build_prompt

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
    #     for text, metadata, distance in hits:
    #         preview = text[:120].replace("\n", " ")
    #         print(f"{metadata['source']} #{metadata['index']} distance={distance:.3f}")
    #         print(preview)

    questions = [
        "How do tools work?",
        "What is the best recipe for pizza?",
    ]
    for question in questions:
        hits = retrieve(collection, model, question, k=3)
        print(f"\nQuestion: {question}")
        for _text, metadata, distance in hits:
            print(f"  {metadata['source']} #{metadata['index']} distance={distance:.3f}")
        print(generate(build_prompt(question, hits)))
        print(format_citations(hits))