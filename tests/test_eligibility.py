from backend.engine.catalog import Product, age_signal, is_shoppable_listing, parse_price
from backend.engine.eligibility import Constraints, is_eligible


def _product(**kwargs):
    defaults = dict(
        product_id="x",
        title="Classic Shirt",
        brand_name="YELLOW",
        category="Shirt",
        price_raw="1500",
        price=1500.0,
        currency="BDT",
        image_urls=["http://example.com/a.jpg"],
        url="http://example.com/p",
        age="unknown",
        accessory=False,
    )
    defaults.update(kwargs)
    return Product(**defaults)


def test_parse_price():
    assert parse_price("5,805.00") == 5805.0
    assert parse_price("137") == 137.0


def test_age_signal_child():
    assert age_signal("Boys T-Shirt (6-8 Years)") == "child"
    assert age_signal("Classic Oxford Shirt") == "unknown"


def test_budget_and_child_rules():
    p = _product(price=5000, price_raw="5000")
    ok, reason = is_eligible(p, Constraints(budget_max=4000))
    assert not ok and reason == "over_budget"

    child = _product(title="Boys Tee (6-8 Years)", age="child")
    ok, reason = is_eligible(child, Constraints(audience="menswear"))
    assert not ok and reason == "child_for_adult"

    ok, reason = is_eligible(_product(age="unknown"), Constraints(audience="kids"))
    assert not ok and reason == "not_verified_child"

    ok, reason = is_eligible(child, Constraints(audience="kids"))
    assert ok


def test_accessory_blocked():
    mask = _product(title="Cotton Face Mask", category="Accessories", accessory=True)
    ok, reason = is_eligible(mask, Constraints(require_apparel=True))
    assert not ok and reason == "accessory"


def test_shoppable_listing_rejects_social_junk_titles():
    assert is_shoppable_listing("TWILL SMART FIT PANT WHITE")
    assert is_shoppable_listing("Fitted Viscose T-Shirt")
    assert not is_shoppable_listing(
        "Bonjour à tous, Petite question entretien pour les pantalons"
    )
    assert not is_shoppable_listing("Vous êtes + jeans ou pontalons chino ?")
    assert not is_shoppable_listing("Plutôt Jeans ou Cargo ?")
    assert not is_shoppable_listing("")

