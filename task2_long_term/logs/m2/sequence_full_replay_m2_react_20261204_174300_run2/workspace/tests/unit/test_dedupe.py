"""Tests for dedupe."""

from lumen.transforms.dedupe import Dedupe


def test_dedupe_keeps_first_record_for_each_id():
    records = [
        {"id": 1, "name": "first"},
        {"id": 2, "name": "other"},
        {"id": 1, "name": "duplicate"},
    ]

    assert Dedupe().apply(records) == records[:2]


def test_dedupe_supports_a_custom_field():
    records = [
        {"category": "a", "name": "first"},
        {"category": "b", "name": "other"},
        {"category": "a", "name": "duplicate"},
    ]

    assert Dedupe(field="category").apply(records) == records[:2]


def test_dedupe_is_registered():
    from lumen.core.registry import get_stage

    assert get_stage("dedupe") is Dedupe
