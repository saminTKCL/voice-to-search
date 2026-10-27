#!/usr/bin/env python3
"""Offline VLM pass: write visual descriptions/attributes with confidence (resumable)."""
from __future__ import annotations

import argparse
import base64
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend import config  # noqa: E402
from backend.engine.openai_client import get_client  # noqa: E402

PROMPT = """Analyze this clothing product photograph.
Title: {title}
Brand: {brand}
Category: {category}

Return ONLY JSON:
{{
  "visual_description": "one sentence describing visible appearance",
  "visual_attributes": {{
    "color": "...",
    "pattern": "solid|striped|checked|printed|embroidered|other",
    "sleeve": "long|short|sleeveless|unknown",
    "style": "...",
    "formality": "casual|smart casual|formal|festive|unknown"
  }},
  "confidence": {{
    "color": 0.0,
    "pattern": 0.0,
    "sleeve": 0.0,
    "style": 0.0,
    "formality": 0.0
  }},
  "source": "AI analysis of product image"
}}
Confidence is 0-1. If unsure, use lower confidence and unknown where needed.
Do not invent fabric composition, price, stock, or exact size/age.
"""


def _load_done(path: Path) -> set[str]:
    done: set[str] = set()
    if not path.exists():
        return done
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                done.add(json.loads(line)["productId"])
            except Exception:
                continue
    return done


def _image_b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def _parse_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        lines = [ln for ln in text.splitlines() if not ln.strip().startswith("```")]
        text = "\n".join(lines).strip()
    return json.loads(text)


def analyze_one(row: dict) -> dict | None:
    pid = row["productId"]
    img_path = config.IMAGE_CACHE_DIR / f"{pid}.jpg"
    if not img_path.exists():
        return None
    client = get_client()
    data_url = f"data:image/jpeg;base64,{_image_b64(img_path)}"
    prompt = PROMPT.format(
        title=row.get("title") or "",
        brand=row.get("brandName") or "",
        category=row.get("category") or "",
    )
    resp = client.chat.completions.create(
        model=config.OPENAI_MODEL,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }
        ],
        max_tokens=400,
        temperature=0.2,
    )
    raw = resp.choices[0].message.content or "{}"
    data = _parse_json(raw)
    data["productId"] = pid
    data["source"] = data.get("source") or "AI analysis of product image"
    return data


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=config.INTELLIGENCE_PATH)
    args = parser.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = _load_done(args.out)

    rows = []
    with config.CATALOG_PATH.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    todo = [r for r in rows if r["productId"] not in done]
    if args.limit:
        todo = todo[: args.limit]

    print(f"total={len(rows)} done={len(done)} todo={len(todo)} workers={args.workers}")
    if not todo:
        return

    with args.out.open("a", encoding="utf-8") as out_f:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(analyze_one, row): row["productId"] for row in todo}
            for fut in tqdm(as_completed(futures), total=len(futures), desc="vlm"):
                pid = futures[fut]
                try:
                    result = fut.result()
                    if result is None:
                        tqdm.write(f"skip no image {pid}")
                        continue
                    out_f.write(json.dumps(result, ensure_ascii=False) + "\n")
                    out_f.flush()
                except Exception as exc:
                    tqdm.write(f"fail {pid}: {exc}")
                    time.sleep(0.5)


if __name__ == "__main__":
    main()
