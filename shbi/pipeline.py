"""Pipeline: raw CSV batch -> checks -> (agent heals if needed) -> DuckDB.

Run it with `python -m shbi.pipeline` or from the dashboard.
"""
import json
import shutil
from datetime import datetime
from pathlib import Path

import pandas as pd

from . import config, db
from .agent import make_signature, run_agent
from .checks import check_batch, volume_alert
from .healer import apply_fix, apply_known_mappings, load_orders, quarantine, suspicious_row_mask
from .masking import Masker
from .memory import get_memory


def _move(path: Path, folder: Path, prefix: str = "") -> Path:
    target = folder / f"{prefix}{path.name}"
    shutil.move(str(path), target)
    return target


def _load_with_row_checks(df: pd.DataFrame, batch_file: str) -> dict:
    """Quarantine bad rows deterministically (no AI needed), load the rest."""
    result = check_batch(df)
    bad = result.bad_row_mask if result.bad_row_mask is not None else pd.Series(False, index=df.index)
    sus = suspicious_row_mask(df)
    masker = Masker()
    masker.register_dataframe(df)

    if sus.any():
        quarantine(df[sus], batch_file, "suspicious instruction-like text (possible prompt injection)")
        db.log_incident(batch_file=batch_file, check_type="prompt_injection",
                        details=f"{int(sus.sum())} rows contained instruction-like text",
                        root_cause="Untrusted data tried to include instructions for the AI",
                        fix_type="quarantine_rows", confidence=1.0, status="quarantined",
                        injection_flags=[{"where": "row values", "value": f"{int(sus.sum())} rows"}],
                        attempts=0, used_memory=False, latency_ms=0, resolved_at=datetime.now())
    bad = bad & ~sus
    if bad.any():
        quarantine(df[bad], batch_file, masker.mask_text(result.summary()))
        db.log_incident(batch_file=batch_file, check_type="row_quality",
                        details=masker.mask_text(result.summary()),
                        root_cause="Invalid rows in an otherwise valid batch",
                        fix_type="quarantine_rows", confidence=1.0, status="quarantined",
                        attempts=0, used_memory=False, latency_ms=0, resolved_at=datetime.now())
    good = df[~(bad | sus)]
    # Exact duplicates were quarantined above; keep the first copy of each order.
    loaded = load_orders(good.drop_duplicates(subset=["order_id"]), batch_file)

    recent = db.query("""SELECT COUNT(*) AS n FROM orders WHERE batch_file <> ?
                         GROUP BY batch_file ORDER BY MAX(loaded_at) DESC LIMIT 10""", [batch_file])
    msg = volume_alert(len(df), recent["n"].tolist())
    if msg:
        db.log_incident(batch_file=batch_file, check_type="volume", details=msg,
                        root_cause="Batch much smaller than usual (possible upstream outage)",
                        fix_type="manual", confidence=0.0, status="alerted", attempts=0,
                        used_memory=False, latency_ms=0)
    return {"loaded": loaded, "quarantined": int((bad | sus).sum()), "volume_alert": msg}


def process_file(path: Path) -> dict:
    batch_file = path.name
    df = pd.read_csv(path)
    df, auto_mapped = apply_known_mappings(df)
    result = check_batch(df)

    if result.schema_ok:
        stats = _load_with_row_checks(df, batch_file)
        _move(path, config.PROCESSED_DIR)
        return {"file": batch_file, "status": "loaded", "auto_mapped": auto_mapped, **stats}

    masker = Masker()
    masker.register_dataframe(df)
    incident_id = db.log_incident(batch_file=batch_file, check_type="schema",
                                  details=masker.mask_text(result.summary()), status="diagnosing")
    state = run_agent(df, result, batch_file, incident_id)
    d = state["diagnosis"]
    fields = dict(root_cause=d["root_cause"], fix_type=d["fix_type"],
                  fix_json={k: d[k] for k in ("column_mapping", "cast_columns", "explanation")},
                  confidence=d["confidence"], status=state["status"],
                  injection_flags=state["injection_flags"], attempts=state["attempts"] + 1,
                  llm_payload=state["llm_payloads"], used_memory=bool(state["similar"]),
                  latency_ms=state["latency_ms"])

    if state["status"] == "auto_healed":
        db.update_incident(incident_id, resolved_at=datetime.now(), **fields)
        if d["fix_type"] == "column_mapping":
            db.save_mapping(d["column_mapping"], incident_id)
        stats = _load_with_row_checks(state["healed_df"], batch_file)
        _move(path, config.PROCESSED_DIR)
        return {"file": batch_file, "status": "auto_healed", "incident": incident_id, **stats}

    if state["status"] == "pending_approval":
        db.update_incident(incident_id, **fields)
        _move(path, config.PENDING_DIR, prefix=f"inc{incident_id}__")
        return {"file": batch_file, "status": "pending_approval", "incident": incident_id,
                "reason": state["reason"]}

    db.update_incident(incident_id, **fields)
    _move(path, config.FAILED_DIR, prefix=f"inc{incident_id}__")
    return {"file": batch_file, "status": "alerted", "incident": incident_id, "reason": state["reason"]}


def run_pipeline() -> list[dict]:
    files = sorted(config.RAW_DIR.glob("*.csv"))
    return [process_file(p) for p in files]


# ---- Human-in-the-loop ------------------------------------------------------
def _pending_file(incident_id: int) -> Path | None:
    matches = list(config.PENDING_DIR.glob(f"inc{incident_id}__*.csv"))
    return matches[0] if matches else None


def approve(incident_id: int, approver: str = "dashboard user") -> dict:
    inc = db.get_incident(incident_id)
    path = _pending_file(incident_id)
    if not inc or inc["status"] != "pending_approval" or path is None:
        return {"ok": False, "message": "Incident is not waiting for approval"}
    fix = json.loads(inc["fix_json"])
    df = pd.read_csv(path)
    df, _ = apply_known_mappings(df)
    healed = apply_fix(df, inc["fix_type"], fix.get("column_mapping", {}), fix.get("cast_columns", []))
    if not check_batch(healed).schema_ok:
        return {"ok": False, "message": "Fix no longer passes checks; reject it and investigate"}
    batch_file = path.name.split("__", 1)[1]
    stats = _load_with_row_checks(healed, batch_file)
    if inc["fix_type"] == "column_mapping":
        db.save_mapping(fix["column_mapping"], incident_id)
    db.update_incident(incident_id, status="approved", resolved_at=datetime.now(),
                       root_cause=f"{inc['root_cause']} (approved by {approver})")
    signature = make_signature(check_batch(df))
    if not json.loads(inc["injection_flags"] or "[]"):
        # Only learn from clean incidents, so an attacker can't "teach" the memory.
        get_memory().remember(incident_id, signature, {"fix_type": inc["fix_type"], **fix}, "healed")
    _move(path, config.PROCESSED_DIR)
    return {"ok": True, "message": f"Approved. Loaded {stats['loaded']} rows, quarantined {stats['quarantined']}."}


def reject(incident_id: int) -> dict:
    path = _pending_file(incident_id)
    if path is None:
        return {"ok": False, "message": "Incident is not waiting for approval"}
    db.update_incident(incident_id, status="rejected", resolved_at=datetime.now())
    _move(path, config.FAILED_DIR)
    return {"ok": True, "message": "Rejected. The batch was moved to data/failed for investigation."}


def reset_all():
    db.reset_warehouse()
    get_memory().clear()
    for folder in (config.RAW_DIR, config.PROCESSED_DIR, config.PENDING_DIR, config.FAILED_DIR):
        for f in folder.glob("*.csv"):
            f.unlink()


if __name__ == "__main__":
    for r in run_pipeline():
        print(r)
