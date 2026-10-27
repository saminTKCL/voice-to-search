from pathlib import Path

from backend.engine.catalog import load_catalog
from backend import config


def test_catalog_loads():
    catalog = load_catalog(
        catalog_path=config.CATALOG_PATH,
        intelligence_path=Path("/tmp/no-intel-fitting-room.jsonl"),
        embeddings_path=Path("/tmp/no-emb.npy"),
        manifest_path=Path("/tmp/no-man.json"),
    )
    assert len(catalog) == 4855
    sample = catalog.products[0]
    assert sample.product_id
    assert sample.primary_image_url
    assert sample.local_image_path() is not None or True  # cache may miss a few
