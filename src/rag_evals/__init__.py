from pathlib import Path

from rag_evals.load import load_documents


def main() -> None:
    documents = load_documents(Path("data"))
    for name, text in documents:
        print(f"{name}: {len(text)} characters")