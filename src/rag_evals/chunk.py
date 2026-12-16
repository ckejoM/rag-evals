from dataclasses import dataclass

@dataclass
class Chunk:
    source: str
    index: int
    text: str

def chunk_document(
    source: str,
    text: str,
    chunk_size: int = 500,
    overlap: int = 100
) -> list[Chunk]:
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    chunks: list[Chunk] = []
    start = 0
    index = 0
    step = chunk_size - overlap

    while start < len(text):
        piece = text[start : start + chunk_size].strip()
        if piece:
            chunks.append(Chunk(source=source, index=index, text=piece))
            index += 1
        start += step
    return chunks