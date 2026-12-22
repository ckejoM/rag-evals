import json
from pathlib import Path


def load_questions(path: Path) -> list[dict[str, str]]:
    text = path.read_text(encoding="utf-8")
    return json.loads(text)


def recall_at_k(results: list[tuple[str, list[str]]]) -> float:
    hits = 0
    for expected, sources in results:
        if expected in sources:
            hits += 1
    return hits / len(results)


def mean_reciprocal_rank(results: list[tuple[str, list[str]]]) -> float:
    total = 0.0
    for expected, sources in results:
        for rank, source in enumerate(sources, start=1):
            if source == expected:
                total += 1 / rank
                break
    return total / len(results)
