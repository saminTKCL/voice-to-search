"""Atomic versioned catalog + embedding snapshots.

Layout:
  data/indexes/
    baseline/
    aarong_stage_a/
    active -> <snapshot_name>   # symlink
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image

from backend import config

logger = logging.getLogger(__name__)

PREPROCESSING_POLICY = "packshot_fullframe_v1"
CATALOG_NAME = "catalog.jsonl"
EMBEDDINGS_NAME = "image_embeddings.npy"
MANIFEST_NAME = "manifest.json"
ACTIVE_NAME = "active"


@dataclass
class SnapshotPaths:
    root: Path
    catalog: Path
    embeddings: Path
    manifest: Path

    @classmethod
    def for_name(cls, name: str, indexes_dir: Path | None = None) -> "SnapshotPaths":
        root = (indexes_dir or config.INDEXES_DIR) / name
        return cls(
            root=root,
            catalog=root / CATALOG_NAME,
            embeddings=root / EMBEDDINGS_NAME,
            manifest=root / MANIFEST_NAME,
        )


def indexes_dir() -> Path:
    return config.INDEXES_DIR


def active_link_path() -> Path:
    return indexes_dir() / ACTIVE_NAME


def resolve_active_snapshot_name() -> Optional[str]:
    link = active_link_path()
    if link.is_symlink():
        target = link.resolve()
        if target.is_dir() and target.parent == indexes_dir().resolve():
            return target.name
        return target.name
    if link.is_file():
        # pointer file containing snapshot name
        name = link.read_text(encoding="utf-8").strip()
        return name or None
    # Legacy fallback: no indexes/active yet
    return None


def snapshot_paths_for_active() -> Optional[SnapshotPaths]:
    name = resolve_active_snapshot_name()
    if not name:
        return None
    paths = SnapshotPaths.for_name(name)
    if paths.manifest.exists() and paths.catalog.exists() and paths.embeddings.exists():
        return paths
    return None


def file_sha256(path: Path, chunk: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def bytes_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def image_content_hash(path: Path) -> str:
    return file_sha256(path)


def catalog_content_hash(catalog_path: Path) -> str:
    return file_sha256(catalog_path)


def load_catalog_rows(catalog_path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with catalog_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def write_catalog_rows(catalog_path: Path, rows: list[dict[str, Any]]) -> None:
    catalog_path.parent.mkdir(parents=True, exist_ok=True)
    with catalog_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_manifest(
    *,
    snapshot_id: str,
    product_ids: list[str],
    embeddings: np.ndarray,
    encoder: str,
    model_id: str,
    image_hashes: dict[str, str],
    catalog_path: Path,
    parent_snapshot_id: str | None = None,
    preprocessing_policy: str = PREPROCESSING_POLICY,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if embeddings.ndim != 2:
        raise ValueError(f"embeddings must be 2-D, got {embeddings.shape}")
    if embeddings.shape[0] != len(product_ids):
        raise ValueError(
            f"embedding rows {embeddings.shape[0]} != product_ids {len(product_ids)}"
        )
    manifest: dict[str, Any] = {
        "snapshot_id": snapshot_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "parent_snapshot_id": parent_snapshot_id,
        "encoder": encoder,
        "model_id": model_id,
        "preprocessing_policy": preprocessing_policy,
        "dim": int(embeddings.shape[1]),
        "dtype": str(embeddings.dtype),
        "count": int(embeddings.shape[0]),
        "product_ids": list(product_ids),
        "image_hashes": image_hashes,
        "catalog_row_count": len(product_ids),
        "catalog_sha256": catalog_content_hash(catalog_path) if catalog_path.exists() else "",
    }
    if extra:
        manifest.update(extra)
    return manifest


@dataclass
class ValidationResult:
    ok: bool
    errors: list[str]
    warnings: list[str]

    def raise_if_invalid(self) -> None:
        if not self.ok:
            raise ValueError("Snapshot validation failed:\n- " + "\n- ".join(self.errors))


def validate_snapshot(
    paths: SnapshotPaths,
    *,
    image_cache_dir: Path | None = None,
    require_images: bool = True,
) -> ValidationResult:
    errors: list[str] = []
    warnings: list[str] = []
    image_cache_dir = image_cache_dir or config.IMAGE_CACHE_DIR

    if not paths.catalog.exists():
        errors.append(f"missing catalog: {paths.catalog}")
    if not paths.embeddings.exists():
        errors.append(f"missing embeddings: {paths.embeddings}")
    if not paths.manifest.exists():
        errors.append(f"missing manifest: {paths.manifest}")
    if errors:
        return ValidationResult(False, errors, warnings)

    manifest = json.loads(paths.manifest.read_text(encoding="utf-8"))
    product_ids = list(manifest.get("product_ids") or [])
    rows = load_catalog_rows(paths.catalog)
    catalog_ids = [r["productId"] for r in rows]

    if catalog_ids != product_ids:
        errors.append(
            "catalog row order / productId sequence does not match manifest.product_ids"
        )

    try:
        emb = np.load(paths.embeddings)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"cannot load embeddings: {exc}")
        return ValidationResult(False, errors, warnings)

    if emb.ndim != 2:
        errors.append(f"embeddings ndim={emb.ndim}, expected 2")
    elif emb.shape[0] != len(product_ids):
        errors.append(
            f"embedding rows {emb.shape[0]} != manifest product_ids {len(product_ids)}"
        )

    expected_dim = manifest.get("dim")
    if expected_dim is not None and emb.ndim == 2 and int(emb.shape[1]) != int(expected_dim):
        errors.append(f"embedding dim {emb.shape[1]} != manifest dim {expected_dim}")

    catalog_hash = catalog_content_hash(paths.catalog)
    declared = manifest.get("catalog_sha256") or ""
    if declared and declared != catalog_hash:
        errors.append("manifest catalog_sha256 does not match catalog.jsonl")

    image_hashes = dict(manifest.get("image_hashes") or {})
    if require_images:
        for pid in product_ids:
            img = image_cache_dir / f"{pid}.jpg"
            if not img.exists():
                for ext in (".jpeg", ".png", ".webp"):
                    alt = image_cache_dir / f"{pid}{ext}"
                    if alt.exists():
                        img = alt
                        break
            if not img.exists():
                errors.append(f"missing image for indexed product {pid}")
                continue
            try:
                with Image.open(img) as im:
                    im.verify()
            except Exception as exc:  # noqa: BLE001
                errors.append(f"corrupt image for {pid}: {exc}")
                continue
            actual = image_content_hash(img)
            expected = image_hashes.get(pid)
            if expected and expected != actual:
                errors.append(f"image hash mismatch for {pid}")

    # Soft check: catalog may have rows not in embeddings only if we require 1:1 —
    # Stage A requires catalog_ids == product_ids, already checked.
    if len(rows) != len(product_ids) and catalog_ids == product_ids:
        warnings.append("unexpected length mismatch after id equality check")

    return ValidationResult(ok=not errors, errors=errors, warnings=warnings)


def activate_snapshot(name: str, *, validate: bool = True) -> Path:
    """Point indexes/active at snapshot `name`. Leaves previous target restorable."""
    paths = SnapshotPaths.for_name(name)
    if validate:
        result = validate_snapshot(paths)
        result.raise_if_invalid()

    indexes_dir().mkdir(parents=True, exist_ok=True)
    link = active_link_path()
    # Atomic-ish replace: write temp symlink then replace
    tmp = indexes_dir() / f".active.tmp.{os.getpid()}"
    if tmp.exists() or tmp.is_symlink():
        tmp.unlink()
    tmp.symlink_to(name)
    os.replace(tmp, link)
    logger.info("Activated index snapshot: %s -> %s", link, name)
    return link


def write_snapshot(
    name: str,
    *,
    rows: list[dict[str, Any]],
    embeddings: np.ndarray,
    product_ids: list[str],
    encoder: str,
    model_id: str,
    image_hashes: dict[str, str],
    parent_snapshot_id: str | None = None,
    extra_manifest: dict[str, Any] | None = None,
    validate: bool = True,
) -> SnapshotPaths:
    """Write a complete snapshot directory. Does not activate."""
    if [r["productId"] for r in rows] != list(product_ids):
        raise ValueError("rows productId order must match product_ids")
    if embeddings.shape[0] != len(product_ids):
        raise ValueError("embeddings row count must match product_ids")

    paths = SnapshotPaths.for_name(name)
    # Write into temp dir then swap to avoid partial publishes
    tmp_root = paths.root.parent / f".{name}.tmp.{os.getpid()}"
    if tmp_root.exists():
        shutil.rmtree(tmp_root)
    tmp_root.mkdir(parents=True)
    tmp_paths = SnapshotPaths(
        root=tmp_root,
        catalog=tmp_root / CATALOG_NAME,
        embeddings=tmp_root / EMBEDDINGS_NAME,
        manifest=tmp_root / MANIFEST_NAME,
    )

    try:
        write_catalog_rows(tmp_paths.catalog, rows)
        np.save(tmp_paths.embeddings, embeddings.astype(np.float32))
        # np.save adds .npy if missing — ensure exact name
        saved = tmp_paths.embeddings
        if not saved.exists():
            alt = Path(str(tmp_paths.embeddings) + ".npy")
            if alt.exists():
                alt.rename(tmp_paths.embeddings)

        manifest = build_manifest(
            snapshot_id=name,
            product_ids=product_ids,
            embeddings=embeddings,
            encoder=encoder,
            model_id=model_id,
            image_hashes=image_hashes,
            catalog_path=tmp_paths.catalog,
            parent_snapshot_id=parent_snapshot_id,
            extra=extra_manifest,
        )
        # Recompute catalog hash after write
        manifest["catalog_sha256"] = catalog_content_hash(tmp_paths.catalog)
        manifest["catalog_row_count"] = len(rows)
        tmp_paths.manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        if validate:
            # Validate against tmp using same relative file layout
            result = validate_snapshot(tmp_paths)
            if not result.ok:
                raise ValueError(
                    "Refusing to publish invalid snapshot:\n- " + "\n- ".join(result.errors)
                )

        if paths.root.exists():
            backup = paths.root.parent / f".{name}.bak.{os.getpid()}"
            if backup.exists():
                shutil.rmtree(backup)
            paths.root.rename(backup)
            try:
                tmp_root.rename(paths.root)
                shutil.rmtree(backup, ignore_errors=True)
            except Exception:
                backup.rename(paths.root)
                raise
        else:
            tmp_root.rename(paths.root)
    finally:
        if tmp_root.exists():
            shutil.rmtree(tmp_root, ignore_errors=True)

    return SnapshotPaths.for_name(name)
