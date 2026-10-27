from __future__ import annotations

from backend import config
from backend.engine.judge_vision import JudgedProduct


def select_recommendations(
    judged: list[JudgedProduct],
    max_products: int | None = None,
) -> list[JudgedProduct]:
    """
    Quality-gated selection: only explicitly judged strong results.
    Relevance (fit) is primary; retrieval_score is secondary among strong.
    Never pad with weak/reject/unjudged.
    """
    max_products = max_products or config.MAX_PRODUCTS
    strong = [
        j
        for j in judged
        if (j.fit or "").lower() == "strong"
    ]
    strong.sort(key=lambda j: j.retrieval_score, reverse=True)
    return strong[:max_products]
