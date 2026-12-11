# IIT Madras internship 2025: sparse vs dense retrieval

Research internship project: BM25 (sparse) and sentence-embedding (dense) search over the same
Elasticsearch index, on a small corpus of AI/NLP topic files (`docs/`). Full write-up:
`Internship_Report.pdf`.

- `embed_index.py`: splits each file into sentence chunks (NLTK) and indexes them with
  all-MiniLM-L6-v2 embeddings (384 dimensions).
- `sparse_demo.py`: interactive BM25 match query.
- `dense_demo.py`: interactive cosine-similarity search on the embeddings.

## Follow-up: spoken queries (December 2026)

[`voice/`](voice/README.md) tests the same search with spoken queries transcribed by Whisper,
on clean and simulated phone-line audio, with measured word error rate and retrieval accuracy.
