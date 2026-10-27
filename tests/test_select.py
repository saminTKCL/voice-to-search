from backend.engine.catalog import Product
from backend.engine.judge_vision import JudgedProduct
from backend.engine.select import select_recommendations


def _jp(pid, fit, score):
    p = Product(
        product_id=pid,
        title=pid,
        brand_name="X",
        category="Shirt",
        price_raw="100",
        price=100,
        currency="BDT",
        image_urls=[],
        url="",
    )
    return JudgedProduct(product=p, fit=fit, reason="t", retrieval_score=score)


def test_select_prefers_strong_and_caps():
    judged = [
        _jp("a", "weak", 0.99),
        _jp("b", "strong", 0.5),
        _jp("c", "strong", 0.8),
        _jp("d", "reject", 0.9),
        _jp("e", "weak", 0.7),
        _jp("f", "strong", 0.6),
    ]
    chosen = select_recommendations(judged, max_products=3)
    assert [c.product.product_id for c in chosen] == ["c", "f", "b"]
