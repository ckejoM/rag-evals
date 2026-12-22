import pytest

from rag_evals.eval import mean_reciprocal_rank, recall_at_k

def test_recall_at_k() -> None:
    results = [
        ("tools.md", ["tools.md", "resources.md"]),
        ("prompts.md", ["tools.md", "resources.md"]),
    ]
    assert recall_at_k(results) == pytest.approx(0.5)

def test_mean_reciprocal_rank() -> None:
    results = [
        ("tools.md", ["tools.md", "resources.md"]),
        ("resources.md", ["tools.md", "resources.md"]),
        ("prompts.md", ["tools.md", "resources.md"]),
    ]
    assert mean_reciprocal_rank(results) == pytest.approx(0.5)