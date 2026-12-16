from pathlib import Path

def load_documents(data_dir: Path) -> list[tuple[str, str]]:
    documents: list[tuple[str, str]] = []
    for path in sorted(data_dir.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        documents.append((path.name, text))
    return documents