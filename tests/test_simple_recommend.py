from __future__ import annotations

import json
from types import SimpleNamespace

from backend.engine import simple_recommend
from backend.engine.catalog import Product
from backend.engine.retrieve_visual import ScoredProduct


class _DummyMessage:
    def __init__(self, content: str):
        self.content = content


class _DummyChoice:
    def __init__(self, content: str):
        self.message = _DummyMessage(content)


class _DummyCompletion:
    def __init__(self, payload: dict):
        self.choices = [_DummyChoice(json.dumps(payload))]


def _make_product(pid: str, category: str = "Panjabi", price: float = 2200.0) -> Product:
    return Product(
        product_id=pid,
        title=f"Sample {category} {pid}",
        brand_name="Aarong",
        category=category,
        price_raw=str(price),
        price=price,
        currency="BDT",
        image_urls=[],
        url="",
    )


def test_filter_conversation_strips_noise_and_extracts_items(monkeypatch):
    captured = {}

    def fake_chat_complete(**kwargs):
        captured["messages"] = kwargs["messages"]
        return _DummyCompletion(
            {
                "items": [
                    {
                        "garment": "Panjabi",
                        "catalog_categories": ["Panjabi"],
                        "audience": "men",
                        "color": "navy blue",
                        "style": "casual",
                        "budget_max": 3000,
                        "brand": None,
                        "visual_search_description": "men's navy blue cotton casual panjabi",
                    }
                ],
            }
        )

    monkeypatch.setattr(simple_recommend, "chat_complete", fake_chat_complete)

    out = simple_recommend.filter_conversation_for_search(
        messages=[
            {"role": "user", "content": "Hello, kemon acho?"},
            {"role": "assistant", "content": "Bhalo! Ki dharoner dress khujchen?"},
            {"role": "user", "content": "Amar ekta navy blue panjabi lagbe 3000 takar moddhe"},
        ],
        catalog_categories=["Panjabi", "Shirt", "T-Shirt"],
    )

    assert len(out["items"]) == 1
    item = out["items"][0]
    assert item["garment"] == "Panjabi"
    assert item["catalog_categories"] == ["Panjabi"]
    assert item["audience"] == "men"
    assert "budget_max" not in item
    assert item["visual_search_description"] == "men's navy blue cotton casual panjabi"
    assert "exclude_shown" not in out
    # Budget talk in the transcript must not leak into the filter system contract
    system = captured["messages"][0]["content"]
    assert "budget_max" not in system
    assert "Ignore any price, budget, or cost" in system


def test_recommend_from_conversation_searches_and_dedupes(monkeypatch):
    def fake_filter(**kwargs):
        return {
            "items": [
                {
                    "garment": "Panjabi",
                    "catalog_categories": ["Panjabi"],
                    "audience": "men",
                    "color": "navy",
                    "style": "casual",
                    "brand": None,
                    "visual_search_description": "men's navy casual panjabi",
                },
                {
                    "garment": "Pyjamas",
                    "catalog_categories": ["Pyjamas"],
                    "audience": "men",
                    "color": "white",
                    "style": None,
                    "brand": None,
                    "visual_search_description": "men's white pyjamas",
                },
            ],
        }

    def fake_retrieve(catalog, vis_desc, constraints, top_k=None, encoder=None):
        if "panjabi" in vis_desc.lower():
            return [
                ScoredProduct(product=_make_product("p1", "Panjabi"), score=0.91),
                ScoredProduct(product=_make_product("p2", "Panjabi"), score=0.88),
            ]
        return [
            ScoredProduct(product=_make_product("p2", "Pyjamas"), score=0.85),
            ScoredProduct(product=_make_product("p3", "Pyjamas"), score=0.82),
        ]

    monkeypatch.setattr(simple_recommend, "filter_conversation_for_search", fake_filter)
    monkeypatch.setattr(simple_recommend, "retrieve_visual", fake_retrieve)

    fake_catalog = SimpleNamespace(
        categories=["Panjabi", "Pyjamas", "Shirt"],
        category_index={"panjabi": "Panjabi", "pyjamas": "Pyjamas", "shirt": "Shirt"},
        encoder_name="fashion_siglip",
    )

    res = simple_recommend.recommend_from_conversation(
        fake_catalog,
        messages=[{"role": "user", "content": "Show me navy panjabi and white pajama"}],
        encoder=object(),
    )

    # p2 appears once across items (dedupe within a single response)
    assert [p["productId"] for p in res["products"]] == ["p1", "p2", "p3"]
    assert res["products"][0] == {
        "productId": "p1",
        "similarity": 0.91,
        "garment": "Panjabi",
    }
    assert set(res["products"][0].keys()) == {"productId", "similarity", "garment"}
    assert "product_ids" not in res
    assert "matched_count" not in res
    assert "items_searched" not in res
    assert "exclude_shown" not in res


def test_filter_empty_conversation_returns_no_items():
    out = simple_recommend.filter_conversation_for_search(
        messages=[],
        conversation_text="",
        catalog_categories=["Shirt"],
    )
    assert out == {"items": []}


def test_recommend_from_conversation_caps_items(monkeypatch):
    def fake_filter(**kwargs):
        return {
            "items": [
                {
                    "garment": f"G{i}",
                    "catalog_categories": ["Shirt"],
                    "audience": "men",
                    "color": None,
                    "style": None,
                    "brand": None,
                    "visual_search_description": f"men shirt {i}",
                }
                for i in range(6)
            ],
        }

    seen_descs: list[str] = []

    def fake_retrieve(catalog, vis_desc, constraints, top_k=None, encoder=None):
        seen_descs.append(vis_desc)
        return [ScoredProduct(product=_make_product(f"id-{vis_desc}"), score=0.9)]

    monkeypatch.setattr(simple_recommend, "filter_conversation_for_search", fake_filter)
    monkeypatch.setattr(simple_recommend, "retrieve_visual", fake_retrieve)
    monkeypatch.setattr(simple_recommend.config, "MAX_RECOMMEND_ITEMS", 4)

    fake_catalog = SimpleNamespace(
        categories=["Shirt"],
        category_index={"shirt": "Shirt"},
        encoder_name="fashion_siglip",
    )
    res = simple_recommend.recommend_from_conversation(
        fake_catalog,
        conversation_text="many items",
        encoder=object(),
    )
    assert len(seen_descs) == 4
    assert len(res["products"]) == 4
    assert all(set(p.keys()) == {"productId", "similarity", "garment"} for p in res["products"])
