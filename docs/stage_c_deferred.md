# Stage C — deferred (after Stage A/B gates)

Out of scope for the Stage A/B implementation pass. Do not start until paired eval gates pass and `aarong_stage_a` (or a successor) is intentionally activated.

## Planned workstream

1. **Full validated Aarong import** into a new atomic snapshot (not a live partial merge).
2. **Incremental indexer** — image hash skip, `pending → processing → complete|failed`, atomic publish of catalog + embeddings + manifest (same contract as `data/indexes/`).
3. **Isolated visual experiments** (one at a time, measured):
   - Multi-image retrieve (aggregate by productId)
   - Color/pattern fingerprint rerank (shortlist only; judge remains quality boundary)
   - SAM white-crop at index time (requires re-embed + eval; crop policy changes distributions)
4. **No Qdrant/FAISS** until NumPy latency/concurrency benchmarks demand it (~20k is expected to remain fine).

## Non-goals (still)

- Importing shopping intelligence / detector photo-search into converse
- Mixing FashionSigLIP vectors into the SigLIP2 ANN
- Static shopper-language alias decision trees
