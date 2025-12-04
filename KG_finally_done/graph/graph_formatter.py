def format_mst(call_id, mst_edges, node_types, call_triplets):
    if not mst_edges:
        return f"Context from Call {call_id}:\n(No semantic links found.)"

    lines = [f"\nContext from Call {call_id}:"]

    for s, rel, t, _ in mst_edges:
        st = node_types.get(s, "unknown")
        tt = node_types.get(t, "unknown")
        lines.append(f"- {s} ({st}) -- '{rel}' --> {t} ({tt})")

    evidence = []
    for rec in call_triplets:
        s, r, t = rec["s"], rec["r"], rec["t"]
        st = node_types.get(s, "")
        tt = node_types.get(t, "")

        if st == "Evidence_Span" or tt == "Evidence_Span":
            evidence.append(f"- Evidence: {s} ({st}) --'{r}'--> {t} ({tt})")

    if evidence:
        lines.append("\nEvidence Snippets:")
        lines.extend(evidence)

    return "\n".join(lines)
