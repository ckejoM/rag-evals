import pytest

from rag_evals.chunk import chunk_document

def test_chunk_document_splits_with_overlap() -> None:
    chunks = chunk_document("doc.md", "a" * 120, chunk_size=50, overlap=10)
    assert len(chunks) == 3
    assert [c.index for c in chunks] == [0, 1, 2]
    assert all(c.source == "doc.md" for c in chunks)
    assert [len(c.text) for c in chunks] == [50, 50, 40]

def test_chunk_document_rejects_invalid_overlap() -> None:
    with pytest.raises(ValueError):
        chunk_document("doc.md", "hello", chunk_size=50, overlap=50)