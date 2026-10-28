from __future__ import annotations

from backend.engine.recovery import recovery_offer_prompt


def test_recovery_prompts_bn_not_stiff_english():
    bn = recovery_offer_prompt("color_remove", language="bn")
    assert "drop the color preference" not in bn.lower()
    assert "?" in bn
    assert any("\u0980" <= ch <= "\u09FF" for ch in bn)


def test_recovery_prompts_en_natural():
    en = recovery_offer_prompt("color_remove", language="en")
    assert "drop the color preference" not in en.lower()
    assert "want me to try that" not in en.lower()
    assert "?" in en


def test_substitute_includes_labels():
    p = recovery_offer_prompt("substitute", language="en", req="Panjabi", alt="Kurta")
    assert "Panjabi" in p and "Kurta" in p
