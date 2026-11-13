from __future__ import annotations

import logging
from collections import OrderedDict
from typing import Optional

import numpy as np
import torch
from PIL import Image

from backend import config

logger = logging.getLogger(__name__)

_TEXT_CACHE_MAX = 256


class VisualEncoder:
    """Text-to-image encoder supporting FashionSigLIP and SigLIP2."""

    def __init__(self, encoder_key: str | None = None, device: str | None = None) -> None:
        self.encoder_key = encoder_key or config.VISUAL_ENCODER
        self.model_id = config.ENCODER_MODELS.get(
            self.encoder_key, config.ENCODER_MODELS["fashion_siglip"]
        )
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self._model = None
        self._preprocess = None
        self._tokenizer = None
        self._kind: Optional[str] = None
        self.dim: Optional[int] = None
        self._text_cache: OrderedDict[str, np.ndarray] = OrderedDict()

    def load(self) -> None:
        if self._model is not None:
            return
        if self.encoder_key == "fashion_siglip" or "fashionSigLIP" in self.model_id:
            self._load_open_clip()
        else:
            self._load_siglip2()

    def _load_open_clip(self) -> None:
        import open_clip

        logger.info("Loading FashionSigLIP via open_clip: %s", self.model_id)
        model, _, preprocess = open_clip.create_model_and_transforms(self.model_id)
        tokenizer = open_clip.get_tokenizer(self.model_id)
        model = model.eval().to(self.device)
        self._model = model
        self._preprocess = preprocess
        self._tokenizer = tokenizer
        self._kind = "open_clip"
        with torch.no_grad():
            # probe dim
            dummy = torch.zeros(1, 3, 224, 224, device=self.device)
            try:
                feat = model.encode_image(dummy)
            except Exception:
                dummy = self._preprocess(Image.new("RGB", (224, 224), color=(128, 128, 128)))
                feat = model.encode_image(dummy.unsqueeze(0).to(self.device))
            self.dim = int(feat.shape[-1])

    def _load_siglip2(self) -> None:
        from transformers import AutoModel, AutoProcessor

        logger.info("Loading SigLIP2: %s", self.model_id)
        processor = AutoProcessor.from_pretrained(self.model_id)
        model = AutoModel.from_pretrained(self.model_id).eval().to(self.device)
        self._model = model
        self._preprocess = processor
        self._tokenizer = processor
        self._kind = "siglip2"
        self.dim = int(getattr(model.config, "projection_dim", None) or getattr(model.config, "hidden_size", 768))

    @torch.inference_mode()
    def encode_images(self, images: list[Image.Image], batch_size: int = 32) -> np.ndarray:
        self.load()
        assert self._model is not None
        vectors: list[np.ndarray] = []
        for i in range(0, len(images), batch_size):
            batch = images[i : i + batch_size]
            if self._kind == "open_clip":
                tensors = torch.stack([self._preprocess(img.convert("RGB")) for img in batch]).to(self.device)
                feats = self._model.encode_image(tensors)
            else:
                inputs = self._preprocess(images=[img.convert("RGB") for img in batch], return_tensors="pt")
                inputs = {k: v.to(self.device) for k, v in inputs.items() if hasattr(v, "to")}
                feats = self._model.get_image_features(**inputs)
                feats = self._as_tensor(feats)
            feats = feats / feats.norm(dim=-1, keepdim=True)
            vectors.append(feats.detach().float().cpu().numpy())
        return np.concatenate(vectors, axis=0) if vectors else np.zeros((0, self.dim or 0), dtype=np.float32)

    @staticmethod
    def _as_tensor(feats):
        import torch

        if torch.is_tensor(feats):
            return feats
        if hasattr(feats, "pooler_output") and feats.pooler_output is not None:
            return feats.pooler_output
        if hasattr(feats, "image_embeds") and feats.image_embeds is not None:
            return feats.image_embeds
        if hasattr(feats, "text_embeds") and feats.text_embeds is not None:
            return feats.text_embeds
        if hasattr(feats, "last_hidden_state"):
            return feats.last_hidden_state.mean(dim=1)
        raise TypeError(f"Unsupported feature type: {type(feats)}")

    def _cache_get(self, text: str) -> Optional[np.ndarray]:
        hit = self._text_cache.get(text)
        if hit is None:
            return None
        self._text_cache.move_to_end(text)
        return hit

    def _cache_put(self, text: str, vec: np.ndarray) -> None:
        self._text_cache[text] = vec
        self._text_cache.move_to_end(text)
        while len(self._text_cache) > _TEXT_CACHE_MAX:
            self._text_cache.popitem(last=False)

    def warm(self, probe_text: str = "men's formal panjabi kurta apparel") -> None:
        """Load weights and run one text encode so first shopper search isn't cold."""
        self.load()
        self.encode_texts([probe_text])
        logger.info(
            "Visual encoder warmed encoder=%s device=%s dim=%s",
            self.encoder_key,
            self.device,
            self.dim,
        )

    @torch.inference_mode()
    def encode_texts(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        self.load()
        assert self._model is not None
        if not texts:
            return np.zeros((0, self.dim or 0), dtype=np.float32)

        # Always return (n, dim). Cache stores 1-D vectors of length dim.
        dim = int(self.dim or 0)
        out = np.zeros((len(texts), max(dim, 1)), dtype=np.float32)
        miss_idx: list[int] = []
        miss_texts: list[str] = []
        for i, t in enumerate(texts):
            cached = self._cache_get(t)
            if cached is not None:
                vec = np.asarray(cached, dtype=np.float32).reshape(-1)
                if dim <= 0:
                    dim = int(vec.shape[0])
                    out = np.zeros((len(texts), dim), dtype=np.float32)
                out[i] = vec
            else:
                miss_idx.append(i)
                miss_texts.append(t)

        if not miss_texts:
            return out if dim > 0 else np.zeros((len(texts), 0), dtype=np.float32)

        vectors: list[np.ndarray] = []
        for i in range(0, len(miss_texts), batch_size):
            batch = miss_texts[i : i + batch_size]
            if self._kind == "open_clip":
                tokens = self._tokenizer(batch).to(self.device)
                feats = self._model.encode_text(tokens)
            else:
                inputs = self._tokenizer(
                    text=batch,
                    padding="max_length",
                    truncation=True,
                    return_tensors="pt",
                )
                inputs = {k: v.to(self.device) for k, v in inputs.items() if hasattr(v, "to")}
                feats = self._model.get_text_features(**inputs)
                feats = self._as_tensor(feats)
            feats = feats / feats.norm(dim=-1, keepdim=True)
            vectors.append(feats.detach().float().cpu().numpy())
        encoded = np.concatenate(vectors, axis=0)
        feat_dim = int(encoded.shape[1])
        if self.dim != feat_dim:
            self.dim = feat_dim
        if out.shape[1] != feat_dim:
            resized = np.zeros((len(texts), feat_dim), dtype=np.float32)
            # copy any already-filled cache hits if widths matched prior dim
            if out.shape[1] == feat_dim:
                resized = out
            out = resized
        for j, idx in enumerate(miss_idx):
            vec = encoded[j].astype(np.float32, copy=False).reshape(-1)
            out[idx] = vec
            self._cache_put(miss_texts[j], vec.copy())
        return out


_ENCODER: Optional[VisualEncoder] = None


def get_encoder(encoder_key: str | None = None) -> VisualEncoder:
    global _ENCODER
    key = encoder_key or config.VISUAL_ENCODER
    if _ENCODER is None or _ENCODER.encoder_key != key:
        _ENCODER = VisualEncoder(encoder_key=key)
    return _ENCODER
