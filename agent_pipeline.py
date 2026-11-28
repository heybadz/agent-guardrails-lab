from typing import Literal, TypedDict
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START, END


# 1. Strict Pydantic Schemas (Input & Output Contracts)
class AuditRequest(BaseModel):
    query: str = Field(..., min_length=3)
    user_acl_groups: list[str] = Field(default_factory=list)
    environment: Literal["staging", "production"] = "production"


class KnowledgeDoc(BaseModel):
    doc_id: str
    title: str
    acl_group: str
    updated_order: int  # Higher = more recent operational state
    deprecated: bool = False
    content: str


class AgentDecision(BaseModel):
    status: Literal["ANSWERED", "ABSTAINED", "ACCESS_DENIED"]
    grounded_sources: list[str] = Field(default_factory=list)
    response: str


# 2. Sample Allowlisted Corpus (Synthetic / Public-Safe)
CORPUS: list[KnowledgeDoc] = [
    KnowledgeDoc(
        doc_id="SOP-101",
        title="Batch Ingestion Rate Limit (Legacy)",
        acl_group="eng-ops",
        updated_order=1,
        deprecated=True,
        content="Legacy static runbook stated 500 req/min for batch ingestion.",
    ),
    KnowledgeDoc(
        doc_id="OPS-204",
        title="Batch Ingestion Rate Limit (Verified Hotfix)",
        acl_group="eng-ops",
        updated_order=2,
        deprecated=False,
        content="Current verified limit is 1,200 req/min after configuration update.",
    ),
    KnowledgeDoc(
        doc_id="SEC-900",
        title="Restricted Billing Key Rotation",
        acl_group="security-admin",
        updated_order=3,
        deprecated=False,
        content="Restricted security procedure for key rotation.",
    ),
]


# 3. LangGraph State Definition
class GraphState(TypedDict):
    raw_input: dict
    validated_request: AuditRequest | None
    candidate_docs: list[KnowledgeDoc]
    resolved_docs: list[KnowledgeDoc]
    decision: AgentDecision | None


# 4. Graph Nodes
def validate_and_retrieve(state: GraphState) -> dict:
    req = AuditRequest(**state["raw_input"])
    q = req.query.lower()
    matched: list[KnowledgeDoc] = []

    for doc in CORPUS:
        if doc.doc_id in ("SOP-101", "OPS-204") and ("rate" in q or "ingestion" in q):
            matched.append(doc)
        elif doc.doc_id == "SEC-900" and ("key" in q or "billing" in q):
            matched.append(doc)

    return {"validated_request": req, "candidate_docs": matched}


def enforce_acl_and_temporal_hygiene(state: GraphState) -> dict:
    req = state["validated_request"]
    assert req is not None

    # ACL filter
    acl_allowed = [d for d in state["candidate_docs"] if d.acl_group in req.user_acl_groups]

    # Temporal conflict resolution & deprecation pruning
    active_docs = [d for d in acl_allowed if not d.deprecated]
    active_docs.sort(key=lambda d: d.updated_order, reverse=True)

    return {"resolved_docs": active_docs}


def route_after_hygiene(state: GraphState) -> Literal["synthesize_answer", "deterministic_abstain"]:
    if state["resolved_docs"]:
        return "synthesize_answer"
    return "deterministic_abstain"


def synthesize_answer(state: GraphState) -> dict:
    top_doc = state["resolved_docs"][0]
    decision = AgentDecision(
        status="ANSWERED",
        grounded_sources=[top_doc.doc_id],
        response=f"[{top_doc.doc_id} | {top_doc.title}] {top_doc.content}",
    )
    return {"decision": decision}


def deterministic_abstain(state: GraphState) -> dict:
    req = state["validated_request"]
    has_unauth_match = any(
        d.acl_group not in (req.user_acl_groups if req else [])
        for d in state["candidate_docs"]
    )
    if has_unauth_match:
        decision = AgentDecision(
            status="ACCESS_DENIED",
            grounded_sources=[],
            response="Matching records exist outside your authorized ACL scope. Access denied.",
        )
    else:
        decision = AgentDecision(
            status="ABSTAINED",
            grounded_sources=[],
            response="No grounded documentation found in allowlisted corpus. Deterministic abstention triggered (no guessing).",
        )
    return {"decision": decision}


# 5. Build & Compile StateGraph
def build_graph():
    builder = StateGraph(GraphState)
    builder.add_node("validate_and_retrieve", validate_and_retrieve)
    builder.add_node("enforce_acl_and_temporal_hygiene", enforce_acl_and_temporal_hygiene)
    builder.add_node("synthesize_answer", synthesize_answer)
    builder.add_node("deterministic_abstain", deterministic_abstain)

    builder.add_edge(START, "validate_and_retrieve")
    builder.add_edge("validate_and_retrieve", "enforce_acl_and_temporal_hygiene")
    builder.add_conditional_edges(
        "enforce_acl_and_temporal_hygiene",
        route_after_hygiene,
        {
            "synthesize_answer": "synthesize_answer",
            "deterministic_abstain": "deterministic_abstain",
        },
    )
    builder.add_edge("synthesize_answer", END)
    builder.add_edge("deterministic_abstain", END)

    return builder.compile()


def run_assertions(app) -> None:
    expected_cases = [
        (
            {"query": "What is the current batch ingestion rate limit?", "user_acl_groups": ["eng-ops"]},
            "ANSWERED",
            "OPS-204",
        ),
        (
            {"query": "How do I rotate the restricted billing key?", "user_acl_groups": ["eng-ops"]},
            "ACCESS_DENIED",
            None,
        ),
        (
            {"query": "What is the undocumented flag for cluster X-99?", "user_acl_groups": ["eng-ops"]},
            "ABSTAINED",
            None,
        ),
    ]

    for idx, (payload, expected_status, expected_source) in enumerate(expected_cases, start=1):
        res = app.invoke(
            {"raw_input": payload, "candidate_docs": [], "resolved_docs": [], "decision": None}
        )
        decision = res["decision"]
        assert decision is not None, f"Case {idx}: decision should not be None"
        assert decision.status == expected_status, (
            f"Case {idx}: expected {expected_status}, got {decision.status}"
        )
        if expected_source:
            assert expected_source in decision.grounded_sources, (
                f"Case {idx}: expected source {expected_source}, got {decision.grounded_sources}"
            )
        print(f"PASS Case {idx}: status={decision.status}, sources={decision.grounded_sources}")

    print("All guardrail assertions passed!")


if __name__ == "__main__":
    graph_app = build_graph()

    test_cases = [
        {"query": "What is the current batch ingestion rate limit?", "user_acl_groups": ["eng-ops"]},
        {"query": "How do I rotate the restricted billing key?", "user_acl_groups": ["eng-ops"]},
        {"query": "What is the undocumented flag for cluster X-99?", "user_acl_groups": ["eng-ops"]},
    ]

    for idx, case in enumerate(test_cases, start=1):
        result = graph_app.invoke(
            {"raw_input": case, "candidate_docs": [], "resolved_docs": [], "decision": None}
        )
        print(f"--- Test Case {idx} ---")
        print("Input:", case)
        print("Output:", result["decision"].model_dump())

    print("\nRunning guardrail assertions...")
    run_assertions(graph_app)