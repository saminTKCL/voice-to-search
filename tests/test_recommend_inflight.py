from __future__ import annotations

import concurrent.futures

from backend.engine import recommend_inflight as inflight


def test_try_acquire_respects_max(monkeypatch, tmp_path):
    db = tmp_path / "recommend_inflight.db"
    monkeypatch.setattr(inflight.config, "RECOMMEND_INFLIGHT_DB_PATH", db)
    monkeypatch.setattr(inflight.config, "MAX_IN_FLIGHT_RECOMMEND", 2)
    monkeypatch.setattr(inflight.config, "RECOMMEND_INFLIGHT_LEASE_TTL_SECONDS", 180.0)
    inflight._INITIALIZED_PATHS.clear()

    a = inflight.try_acquire()
    b = inflight.try_acquire()
    c = inflight.try_acquire()

    assert a is not None
    assert b is not None
    assert c is None
    assert inflight.inflight_count() == 2

    inflight.release(a)
    assert inflight.inflight_count() == 1

    d = inflight.try_acquire()
    assert d is not None
    assert inflight.inflight_count() == 2

    inflight.release(b)
    inflight.release(d)
    assert inflight.inflight_count() == 0


def test_recommend_slot_releases_on_exit(monkeypatch, tmp_path):
    db = tmp_path / "recommend_inflight.db"
    monkeypatch.setattr(inflight.config, "RECOMMEND_INFLIGHT_DB_PATH", db)
    monkeypatch.setattr(inflight.config, "MAX_IN_FLIGHT_RECOMMEND", 1)
    monkeypatch.setattr(inflight.config, "RECOMMEND_INFLIGHT_LEASE_TTL_SECONDS", 180.0)
    inflight._INITIALIZED_PATHS.clear()

    with inflight.recommend_slot() as lease:
        assert lease is not None
        assert inflight.inflight_count() == 1
        with inflight.recommend_slot() as blocked:
            assert blocked is None

    assert inflight.inflight_count() == 0


def test_concurrent_acquire_never_exceeds_max(monkeypatch, tmp_path):
    db = tmp_path / "recommend_inflight.db"
    monkeypatch.setattr(inflight.config, "RECOMMEND_INFLIGHT_DB_PATH", db)
    monkeypatch.setattr(inflight.config, "MAX_IN_FLIGHT_RECOMMEND", 3)
    monkeypatch.setattr(inflight.config, "RECOMMEND_INFLIGHT_LEASE_TTL_SECONDS", 180.0)
    inflight._INITIALIZED_PATHS.clear()

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        leases = list(pool.map(lambda _: inflight.try_acquire(), range(16)))

    held = [x for x in leases if x is not None]
    assert len(held) == 3
    assert inflight.inflight_count() == 3
    for lid in held:
        inflight.release(lid)
    assert inflight.inflight_count() == 0
