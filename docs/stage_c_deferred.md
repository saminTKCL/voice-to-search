# Stage C — deferred (after Stage A/B gates)

Out of scope for the Stage A/B implementation pass. Do not start until paired eval gates pass and `aarong_stage_a` (or a successor) is intentionally activated.

## Retrieve upgrade (done ahead of Stage C)

**In-process FAISS `IndexFlatIP` + category/age inverted indexes** is the current retrieve path
(`backend/engine/retrieve_index.py`, `retrieve_visual.py`). Exact IP on L2-normalized SigLIP vectors
matches the former NumPy `@` ranking; category seeds avoid full-catalog Python scans.

At very large candidate sets (loose filters / 100k+), upgrade subset search to HNSW/IVF-IP.
**Qdrant** (or similar) only when multi-process / multi-host serving needs an external vector DB.

## Planned workstream

1. **Full validated Aarong import** into a new atomic snapshot (not a live partial merge).
2. **Incremental indexer** — image hash skip, `pending → processing → complete|failed`, atomic publish of catalog + embeddings + manifest (same contract as `data/indexes/`).
3. **Isolated visual experiments** (one at a time, measured):
   - Multi-image retrieve (aggregate by productId)
   - Color/pattern fingerprint rerank (shortlist only; judge remains quality boundary)
   - SAM white-crop at index time (requires re-embed + eval; crop policy changes distributions)
4. **External vector DB (Qdrant/etc.)** — only after in-process FAISS + partitioned indexes are insufficient for concurrency/scale.

## Non-goals (still)

- Importing shopping intelligence / detector photo-search into converse
- Mixing FashionSigLIP vectors into the SigLIP2 ANN
- Static shopper-language alias decision trees
