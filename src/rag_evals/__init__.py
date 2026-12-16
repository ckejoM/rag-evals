from pathlib import Path

from rag_evals.chunk import Chunk, chunk_document
from rag_evals.load import load_documents


def main() -> None:
    documents = load_documents(Path("data"))
    all_chunks: list[Chunk] = []
    for name, text in documents:
        chunks = chunk_document(name, text, chunk_size=500, overlap=100)
        all_chunks.extend(chunks)
        print(f"{name}: {len(chunks)} chunks")
        
    print(f"Total: {len(all_chunks)} chunks")
    print("\nFirst chunk preview:")
    print(all_chunks[0])