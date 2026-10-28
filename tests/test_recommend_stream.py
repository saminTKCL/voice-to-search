from __future__ import annotations

from backend.engine.pipeline import RecommendationService


def test_recommend_events_method_exists():
    assert callable(getattr(RecommendationService, "recommend_events", None))


def test_recommend_stream_route_registered():
    from backend.app import app

    paths = {getattr(r, "path", None) for r in app.routes}
    assert "/v1/recommend/stream" in paths
