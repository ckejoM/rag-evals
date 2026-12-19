from pathlib import Path

from rag_evals.chunk import Chunk, chunk_document
from rag_evals.load import load_documents
from rag_evals.embed import load_model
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
    print(f"Stored: {collection.count()} chunks")