import heapq

def build_graph(call_triplets):
    graph = {}
    for rec in call_triplets:
        s, r, t, score = rec["s"], rec["r"], rec["t"], rec["score"]
        w = 1 - score

        graph.setdefault(s, []).append((t, r, w))
        graph.setdefault(t, []).append((s, r, w))
    return graph


def mst(graph):
    if not graph:
        return []

    start = next(iter(graph))
    visited = {start}

    edges_heap = [
        (w, start, nb, rel) for nb, rel, w in graph[start]
    ]
    heapq.heapify(edges_heap)

    mst_edges = []

    while edges_heap:
        w, a, b, rel = heapq.heappop(edges_heap)
        if b in visited:
            continue

        visited.add(b)
        mst_edges.append((a, rel, b, w))

        for nb, rel2, w2 in graph[b]:
            if nb not in visited:
                heapq.heappush(edges_heap, (w2, b, nb, rel2))

    return mst_edges
