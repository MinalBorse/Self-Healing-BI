import json

import pytest

from shbi.generate_data import make_batch
from shbi.masking import Masker, PIILeakError


@pytest.fixture
def batch():
    return make_batch(50, seed=1)


def test_detects_pii_columns_by_name(batch):
    found = Masker.detect_pii_columns(batch)
    assert found == {"customer_name": "name", "customer_email": "email", "customer_phone": "phone"}


def test_detects_renamed_pii_columns_by_content(batch):
    renamed = batch.rename(columns={"customer_email": "contact", "customer_name": "c1"})
    found = Masker.detect_pii_columns(renamed)
    assert found.get("contact") == "email"
    assert found.get("c1") == "name"
    assert "product" not in found and "city" not in found


def test_profile_contains_no_raw_pii(batch):
    m = Masker()
    profile = json.dumps(m.column_profile(batch))
    for col in ("customer_name", "customer_email", "customer_phone"):
        for v in batch[col].astype(str):
            assert v not in profile
    assert "<EMAIL_1>" in profile and "<NAME_1>" in profile


def test_placeholders_are_consistent(batch):
    m = Masker()
    email = batch.customer_email.iloc[0]
    assert m.mask_text(f"Error for {email}") == m.mask_text(f"Again {email}").replace("Again", "Error for")


def test_mask_text_catches_free_text_emails_and_phones():
    m = Masker()
    out = m.mask_text("Contact jane.doe@example.com or (555) 123-4567 about order 123")
    assert "jane.doe@example.com" not in out and "123-4567" not in out
    assert "order 123" in out


def test_prices_and_timestamps_are_not_masked():
    m = Masker()
    text = "Revenue 736266.7899 on 2026-10-12 19:58:50 for order c52ba990-c77"
    assert m.mask_text(text) == text


def test_privacy_gate_blocks_unmasked_payload(batch):
    """Safety net: even if masking had a bug, raw PII can't leave."""
    m = Masker()
    m.register_dataframe(batch)
    raw_payload = json.dumps(batch.head(3).to_dict(orient="records"), default=str)
    with pytest.raises(PIILeakError):
        m.assert_no_pii(raw_payload)


def test_privacy_gate_allows_masked_payload(batch):
    m = Masker()
    m.assert_no_pii(json.dumps(m.column_profile(batch)))


def test_unmask_restores_locally(batch):
    m = Masker()
    email = batch.customer_email.iloc[0]
    assert m.unmask(m.mask_text(email)) == email
