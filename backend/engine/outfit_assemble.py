from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product as iterproduct
from typing import Optional

from backend.engine.catalog import Product
from backend.engine.judge_vision import JudgedProduct
from backend.engine.outfit_retrieve import ItemCandidates


@dataclass
class OutfitCombination:
    pieces: list[tuple[str, str, JudgedProduct]]  # (item_id, role, judged)
    total_price: Optional[float] = None

    @property
    def products(self) -> list[Product]:
        return [j.product for _, _, j in self.pieces]

    def to_meta(self, outfit_id: str, completeness: str = "complete") -> dict:
        return {
            "outfitId": outfit_id,
            "completeness": completeness,
            "items": [
                {
                    "item_id": item_id,
                    "role": role,
                    "productId": j.product.product_id,
                }
                for item_id, role, j in self.pieces
            ],
            "total_price": self.total_price,
        }


def _price_sum(products: list[Product]) -> Optional[float]:
    total = 0.0
    any_price = False
    for p in products:
        if p.price is not None:
            total += float(p.price)
            any_price = True
    return total if any_price else None


def assemble_combinations(
    item_candidates: list[ItemCandidates],
    *,
    budget_max: Optional[float] = None,
    max_per_role: int = 4,
    max_combinations: int = 12,
) -> tuple[list[OutfitCombination], Optional[str]]:
    """
    Build candidate outfits from strong per-item lists.
    Returns (combinations, failure_stage_if_empty).
    """
    if not item_candidates:
        return [], "unsupported_requirement"

    strong_lists: list[list[tuple[str, str, JudgedProduct]]] = []
    for ic in item_candidates:
        if not ic.strong:
            # Cannot form complete outfit
            if ic.failure == "no_eligible_for_role":
                return [], "no_eligible_for_role"
            if ic.failure == "all_rejected_by_product_judge":
                return [], "all_rejected_by_product_judge"
            return [], "all_rejected_by_product_judge"
        sliced = ic.strong[:max_per_role]
        strong_lists.append([(ic.item_id, ic.role, j) for j in sliced])

    combos: list[OutfitCombination] = []
    budget_blocked = 0
    for bundle in iterproduct(*strong_lists):
        pieces = list(bundle)
        # Unique product IDs across roles
        pids = [j.product.product_id for _, _, j in pieces]
        if len(set(pids)) != len(pids):
            continue
        products = [j.product for _, _, j in pieces]
        total = _price_sum(products)
        if budget_max is not None and total is not None and total > budget_max:
            budget_blocked += 1
            continue
        combos.append(OutfitCombination(pieces=pieces, total_price=total))
        if len(combos) >= max_combinations:
            break

    if not combos:
        if budget_blocked:
            return [], "budget_blocks_combinations"
        return [], "no_compatible_combination"

    return combos, None


def partial_from_strong(
    item_candidates: list[ItemCandidates],
    *,
    max_cards: int = 3,
) -> OutfitCombination | None:
    """Collect up to max_cards strong singles across items for partial response."""
    pieces: list[tuple[str, str, JudgedProduct]] = []
    for ic in item_candidates:
        if ic.strong:
            pieces.append((ic.item_id, ic.role, ic.strong[0]))
        if len(pieces) >= max_cards:
            break
    if not pieces:
        return None
    products = [j.product for _, _, j in pieces]
    return OutfitCombination(pieces=pieces, total_price=_price_sum(products))
