import chromadb

from rag_evals.chunk import Chunk

CHROMA_PATH = "chroma_db"
COLLECTION_NAME = "chunks"


def store_chunks(
    chunks: list[Chunk],
    vectors,
    collection_name: str = COLLECTION_NAME,
) -> chromadb.Collection:
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = client.get_or_create_collection(name=collection_name)

    collection.upsert(
        ids=[f"{chunk.source}:{chunk.index}" for chunk in chunks],
        documents=[chunk.text for chunk in chunks],
        embeddings=vectors.tolist(),
        metadatas=[
            {"source": chunk.source, "index": chunk.index}
            for chunk in chunks
        ],
    )
    return collection
