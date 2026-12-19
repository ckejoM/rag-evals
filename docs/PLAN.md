# Project plan

A small RAG (retrieval-augmented generation) system in Python: answer questions over local documents, cite the sources, trace each question, and measure retrieval with a small eval set.
Each milestone ends with a quiz and an annotated tag.

Legend: [x] done, [ ] to do. Commit messages are planned, not final.

Learning method: the mentor shows small code pieces and explains them, Jovan types them, runs them, and changes them. Short quiz after each step, milestone quiz at the end.

## M0 - Python project, documents, chunks (tag `v0.1.0`) - DONE

- [x] `chore: scaffold Python RAG project with uv`
- [x] `feat: load local documents`
- [x] `feat: split documents into chunks`
- [x] M0 quiz, tag `v0.1.0`, public repo on GitHub

## M1 - Embeddings and retrieval (tag `v0.2.0`)

Learning: an embedding is a vector, similarity search, top-k.

- [x] `feat: embed chunks and store them in Chroma`
- [x] `feat: retrieve top-k chunks for a question`
- [x] Exercise: print retrieved chunks for two questions, one the docs can answer and one they cannot
- [x] M1 quiz, then tag `v0.2.0`

Quiz:

1. Why must the question be embedded with the same model as the chunks?
2. What does top-k mean, and what is the cost of making k large?

## M2 - Answer with citations (tag `v0.3.0`)

Learning: the prompt is built from retrieved chunks; the model should cite them and say when the answer is not in the context.

- [x] `feat: answer a question from retrieved chunks`
- [ ] `feat: include citations in the answer`
- [ ] M2 quiz, then tag `v0.3.0`

Quiz:

1. What is the difference between a retrieval failure and a generation failure?
2. Why tell the model to say it does not know when the chunks do not contain the answer?

## M3 - Eval set and one comparison (tag `v0.4.0`)

Learning: a golden set, recall@k, MRR. Evaluation before tuning.

- [ ] `test: add retrieval eval set`
- [ ] `feat: report recall@k and MRR`
- [ ] `docs: compare two chunk sizes`
- [ ] M3 quiz, then tag `v0.4.0`

Quiz:

1. What does recall@k measure that MRR does not?
2. Why write the eval set before changing chunk size?

## M4 - Trace, README, done (tag `v1.0.0`)

Learning: a trace shows where time went and which chunks were used.

- [ ] `feat: trace retrieval and generation`
- [ ] `test: cover chunking and retrieval metrics`
- [ ] `docs: add README with eval results`
- [ ] M4 quiz, then tag `v1.0.0`

Quiz:

1. If the answer is wrong, how does the trace help you see whether retrieval or generation failed?
2. What number from this project would you say in an interview, and what tradeoff goes with it?

## Out of scope

- LangChain as the core (optional short look only, after the base RAG works)
- Hybrid search, reranking, and permission filters, unless one of them is the single comparison in M3
- A web UI
- Paid hosted models