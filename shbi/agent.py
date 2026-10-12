"""The self-healing agent, built as a LangGraph state machine.

retrieve -> diagnose -> decide -> heal -> verify -> remember
                          |                  |
                          |                  +-> (fails) back to diagnose, max 2 attempts
                          +-> request_approval  (medium confidence or suspected injection)
                          +-> alert             (low confidence, invalid fix, manual)
"""
import time
from typing import Any, TypedDict

import pandas as pd
from langgraph.graph import END, START, StateGraph

from . import config, llm
from .checks import CheckResult, check_batch
from .guardrails import scan_for_injection, validate_fix
from .healer import apply_fix, suspicious_row_mask
from .masking import Masker
from .memory import get_memory


class AgentState(TypedDict, total=False):
    # inputs
    df: Any                # the broken batch (pandas DataFrame, never sent to the LLM)
    batch_file: str
    incident_id: int
    check: Any             # CheckResult
    # working state
    masker: Any
    signature: str
    original_signature: str
    column_profile: list
    injection_flags: list
    similar: list
    diagnosis: dict
    validation_problems: list
    attempts: int
    previous_attempts: list
    healed_df: Any
    llm_payloads: list
    # outputs
    status: str            # auto_healed | pending_approval | alerted
    reason: str


def make_signature(check: CheckResult) -> str:
    return (f"missing={sorted(check.missing_columns)} unexpected={sorted(check.unexpected_columns)} "
            f"type_issues={sorted(check.type_issues)}")


# ---- nodes ------------------------------------------------------------------
def retrieve(state: AgentState) -> AgentState:
    masker = Masker()
    df, check = state["df"], state["check"]
    profile = masker.column_profile(df)
    # Scan column names and *every* value (not just the samples) for injection attempts.
    sus = suspicious_row_mask(df)
    flags = scan_for_injection(df.columns, {c["name"]: c["samples"] for c in profile})
    if sus.any() and not any(f["where"].startswith("value") for f in flags):
        flags.append({"where": "row values", "value": f"{int(sus.sum())} rows contain instruction-like text"})
    signature = make_signature(check)
    similar = get_memory().similar(signature, masker=masker)
    return {"masker": masker, "column_profile": profile, "injection_flags": flags,
            "signature": signature, "original_signature": signature, "similar": similar, "attempts": 0,
            "previous_attempts": [], "llm_payloads": []}


def diagnose(state: AgentState) -> AgentState:
    masker: Masker = state["masker"]
    check: CheckResult = state["check"]
    ctx = {
        "error_summary": masker.mask_text(check.summary()),
        "column_profile": state["column_profile"],
        "missing_columns": check.missing_columns,
        "unexpected_columns": check.unexpected_columns,
        "type_issues": check.type_issues,
        "injection_flags": state["injection_flags"],
        "similar_incidents": state["similar"],
        "previous_attempts": state["previous_attempts"],
        "signature": state["signature"],
    }
    diag = llm.diagnose(ctx, masker)
    payloads = state["llm_payloads"] + [llm.OUTBOUND_LOG[-1]["payload"]]
    return {"diagnosis": diag.model_dump(), "llm_payloads": payloads}


def decide(state: AgentState) -> AgentState:
    d = state["diagnosis"]
    current = state.get("healed_df") if state.get("healed_df") is not None else state["df"]
    problems = validate_fix(d["fix_type"], d["column_mapping"], current.columns, d["cast_columns"])
    return {"validation_problems": problems}


def route_after_decide(state: AgentState) -> str:
    d = state["diagnosis"]
    if state["validation_problems"] or d["fix_type"] == "manual":
        return "alert"
    suspicious = bool(state["injection_flags"]) or d["suspicious_input"]
    if suspicious:
        return "request_approval"  # never auto-heal when someone may be manipulating the AI
    if d["confidence"] >= config.AUTO_HEAL_THRESHOLD:
        return "heal"
    if d["confidence"] >= config.APPROVAL_THRESHOLD:
        return "request_approval"
    return "alert"


def heal(state: AgentState) -> AgentState:
    d = state["diagnosis"]
    base = state.get("healed_df") if state.get("healed_df") is not None else state["df"]
    return {"healed_df": apply_fix(base, d["fix_type"], d["column_mapping"], d["cast_columns"])}


def verify(state: AgentState) -> AgentState:
    result = check_batch(state["healed_df"])
    if result.schema_ok:
        return {"status": "auto_healed", "reason": "Fix verified: batch passes schema checks"}
    attempts = state["attempts"] + 1
    prev = state["previous_attempts"] + [{"fix": state["diagnosis"], "still_failing": result.summary()}]
    return {"attempts": attempts, "previous_attempts": prev, "check": result,
            "column_profile": state["masker"].column_profile(state["healed_df"]),
            "signature": make_signature(result)}


def route_after_verify(state: AgentState) -> str:
    if state.get("status") == "auto_healed":
        return "remember"
    return "diagnose" if state["attempts"] < config.MAX_HEAL_ATTEMPTS else "alert"


def remember(state: AgentState) -> AgentState:
    d = state["diagnosis"]
    fix = {k: d[k] for k in ("fix_type", "column_mapping", "cast_columns")}
    get_memory().remember(state["incident_id"], state["original_signature"], fix, "healed")
    return {}


def request_approval(state: AgentState) -> AgentState:
    why = "possible prompt injection detected" if (state["injection_flags"] or state["diagnosis"]["suspicious_input"]) \
        else f"confidence {state['diagnosis']['confidence']:.2f} is below the auto-heal threshold"
    return {"status": "pending_approval", "reason": f"Waiting for human approval: {why}"}


def alert(state: AgentState) -> AgentState:
    problems = state.get("validation_problems") or []
    reason = "; ".join(problems) if problems else state["diagnosis"]["root_cause"]
    return {"status": "alerted", "reason": f"Needs a human: {reason}"}


def build_graph():
    g = StateGraph(AgentState)
    for name, fn in [("retrieve", retrieve), ("diagnose", diagnose), ("decide", decide), ("heal", heal),
                     ("verify", verify), ("remember", remember),
                     ("request_approval", request_approval), ("alert", alert)]:
        g.add_node(name, fn)
    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "diagnose")
    g.add_edge("diagnose", "decide")
    g.add_conditional_edges("decide", route_after_decide, ["heal", "request_approval", "alert"])
    g.add_edge("heal", "verify")
    g.add_conditional_edges("verify", route_after_verify, ["remember", "diagnose", "alert"])
    for n in ("remember", "request_approval", "alert"):
        g.add_edge(n, END)
    return g.compile()


GRAPH = build_graph()


def run_agent(df: pd.DataFrame, check: CheckResult, batch_file: str, incident_id: int) -> dict:
    start = time.perf_counter()
    state = GRAPH.invoke({"df": df, "check": check, "batch_file": batch_file, "incident_id": incident_id})
    state["latency_ms"] = int((time.perf_counter() - start) * 1000)
    return state
