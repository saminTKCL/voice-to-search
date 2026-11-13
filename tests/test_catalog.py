from backend.engine.catalog import CatalogIndex, Product, _add_category_aliases
from backend.engine.category_resolver import build_category_index, resolve_to_catalog_categories


def test_catalog_index_and_aliases():
    categories = ["Panjabi", "Pyjamas", "Shirt", "T-Shirt", "Saree"]
    idx = build_category_index(categories)
    _add_category_aliases(idx)

    assert resolve_to_catalog_categories(
        garment_value="পাঞ্জাবি",
        candidates=None,
        catalog_index=idx,
    ) == ["Panjabi"]
    assert resolve_to_catalog_categories(
        garment_value="tee",
        candidates=None,
        catalog_index=idx,
    ) == ["T-Shirt"]


def test_catalog_remember_products_bounds_working_set():
    cat = CatalogIndex(
        products=[],
        by_id={},
        embeddings=None,
        embedding_ids=[],
        encoder_name="fashion_siglip",
        intelligence_count=0,
        backend="vto",
        product_count_hint=100,
    )
    p = Product(
        product_id="p1",
        title="Navy Panjabi",
        brand_name="Aarong",
        category="Panjabi",
        price_raw="2500",
        price=2500.0,
        currency="BDT",
        image_urls=["https://example.com/1.jpg"],
        url="https://example.com/p1",
    )
    cat.remember_products([p])
    assert cat.get("p1") is p
    assert len(cat) == 100
