# Chunk Size Comparison

Measured on the 20-question retrieval eval set (`eval/questions.json`) with `all-MiniLM-L6-v2` embeddings, Chroma persistent collections (`chunks_500` and `chunks_1200`), and `k=3`.

| `chunk_size` | `overlap` | Chunks | `recall@3` | `MRR` |
| --- | --- | --- | --- | --- |
| 500 | 100 | 125 | 1.00 | 1.00 |
| 1200 | 200 | 51 | 1.00 | 0.97 |

## Takeaways

- Both configurations found the expected file within the top 3 hits for all 20 questions (`recall@3 = 1.00`).
- `MRR` separated them: at `chunk_size=1200`, one question's expected source dropped from rank 1 to rank 2 (`0.97` vs `1.00`).
- Tradeoff: smaller chunks (`500`) give sharper embeddings and higher top-1 ranking here, at the cost of more chunks to embed and store (`125` vs `51`) and less surrounding context per chunk for generation.
- Caveat: the eval set checks the expected filename across 3 distinct docs, not whether the exact answering span is inside the chunk.
