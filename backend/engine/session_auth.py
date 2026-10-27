from __future__ import annotations

import hashlib
import hmac
import secrets
from typing import Optional


def mint_session_token() -> str:
    """Unguessable opaque credential for the client."""
    return secrets.token_urlsafe(32)


def mint_recommendation_id() -> str:
    return f"rec_{secrets.token_urlsafe(16)}"


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def verify_token(raw_token: Optional[str], stored_hash: Optional[str]) -> bool:
    if not raw_token or not stored_hash:
        return False
    return hmac.compare_digest(hash_token(raw_token), stored_hash)
