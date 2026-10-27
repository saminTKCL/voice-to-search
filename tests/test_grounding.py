from backend.engine.pipeline import _looks_like_product_promise
from backend.engine.dialog_policy import compose_search_message
from backend.engine.session import SessionState


def test_product_promise_detection():
    assert _looks_like_product_promise("Here are some blue shirts")
    assert not _looks_like_product_promise("Are you shopping for menswear or womenswear?")


def test_empty_search_honest_message():
    s = SessionState(session_id="g1")
    s.apply_operations(
        [
            {"slot": "language", "operation": "replace", "value": "en", "source": "explicit"},
        ]
    )
    s.working_assumption = "T-Shirt"
    msg = compose_search_message(s, "Here are some blue outfits for you!", [])
    assert "couldn't find" in msg.lower() or "could not find" in msg.lower()
    assert "here are" not in msg.lower()
