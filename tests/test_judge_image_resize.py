from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from backend.engine.catalog import Product
from backend.engine import judge_vision


def test_judge_image_is_resized_jpeg(tmp_path: Path, monkeypatch):
    big = tmp_path / "p1.jpg"
    Image.fromarray(np.zeros((1200, 900, 3), dtype=np.uint8)).save(big, quality=95)
    p = Product(
        product_id="p1",
        title="t",
        brand_name="b",
        category="Shirt",
        price_raw="100",
        price=100.0,
        currency="BDT",
        image_urls=[],
        url="",
    )
    monkeypatch.setattr(Product, "local_image_path", lambda self: big)
    judge_vision._JUDGE_IMAGE_CACHE.clear()
    url = judge_vision._image_data_url(p)
    assert url and url.startswith("data:image/jpeg;base64,")
    # Second call hits cache
    assert judge_vision._image_data_url(p) == url
