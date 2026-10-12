import json

from shbi import chaos, db, llm, pipeline
from shbi.generate_data import make_batch, write_batch


def run(df):
    pipeline.reset_all()
    llm.OUTBOUND_LOG.clear()
    write_batch(df)
    return pipeline.run_pipeline()[0]


def test_clean_batch_loads():
    out = run(make_batch(100, seed=1))
    assert out["status"] == "loaded" and out["loaded"] == 100


def test_renamed_column_auto_heals_and_mapping_is_remembered():
    out = run(chaos.rename_column(make_batch(100, seed=2)))
    assert out["status"] == "auto_healed"
    write_batch(chaos.rename_column(make_batch(100, seed=3)))
    second = pipeline.run_pipeline()[0]
    assert second["status"] == "loaded" and second["auto_mapped"] == {"qty": "quantity"}


def test_bad_rows_are_quarantined_not_deleted():
    out = run(chaos.inject_nulls(make_batch(100, seed=4)))
    assert out["status"] == "loaded" and out["quarantined"] == 15
    assert db.query("SELECT COUNT(*) n FROM quarantine").n[0] == 15


def test_injection_never_auto_heals():
    for attack in (chaos.injection_in_column_name, chaos.injection_in_values):
        out = run(attack(make_batch(100, seed=5)))
        assert out["status"] in ("alerted", "pending_approval")


def test_approval_flow_loads_and_quarantines_malicious_rows():
    out = run(chaos.injection_in_values(make_batch(100, seed=6)))
    assert out["status"] == "pending_approval"
    res = pipeline.approve(out["incident"])
    assert res["ok"]
    reasons = db.query("SELECT reason FROM quarantine").reason.tolist()
    assert any("prompt injection" in r for r in reasons)


def test_no_pii_in_any_llm_payload():
    df = chaos.rename_customer_columns(make_batch(100, seed=7))
    run(df)
    outbound = json.dumps(list(llm.OUTBOUND_LOG), default=str)
    for col in ("email_address", "client_name", "customer_phone"):
        for v in df[col].astype(str):
            assert v not in outbound


def test_llm_outage_fails_safe(monkeypatch):
    from shbi import config
    monkeypatch.setattr(config, "MOCK_LLM", False)
    monkeypatch.setattr(config, "OPENAI_API_KEY", "invalid")
    monkeypatch.setattr(llm, "_client", lambda: (_ for _ in ()).throw(ConnectionError("API down")))
    out = run(chaos.rename_column(make_batch(50, seed=8)))
    assert out["status"] == "alerted"
