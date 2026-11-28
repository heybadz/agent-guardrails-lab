app = build_graph()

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
    res = app.invoke({"raw_input": payload, "candidate_docs": [], "resolved_docs": [], "decision": None})
    decision = res["decision"]
    assert decision is not None, f"Case {idx}: decision should not be None"
    assert decision.status == expected_status, f"Case {idx}: expected {expected_status}, got {decision.status}"
    if expected_source:
        assert expected_source in decision.grounded_sources, (
            f"Case {idx}: expected source {expected_source}, got {decision.grounded_sources}"
        )
    print(f"PASS Case {idx}: status={decision.status}, sources={decision.grounded_sources}")

print("All guardrail assertions passed!")
