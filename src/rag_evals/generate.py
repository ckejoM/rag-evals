import ollama

MODEL_NAME = "llama3.2:3b"

def generate(prompt: str) -> str:
    response = ollama.chat(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
    )
    return response["message"]["content"]

def build_prompt(question: str, hits: list[tuple[str, dict, float]]) -> str:
    parts: list[str] = []
    for text, metadata, _distance in hits:
        label = f"{metadata['source']} #{metadata['index']}"
        parts.append(f"[{label}]\n{text}")
    context = "\n\n".join(parts)

    return (
        "Answer the question using only the context below.\n"
        "If the context does not contain the answer, say you do not know.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n"
    )

def format_citations(hits: list[tuple[str, dict, float]]) -> str:
    labels = [
        f"{metadata['source']} #{metadata['index']}"
        for _text, metadata, _distance in hits
    ]
    return "Sources: " + ", ".join(labels)