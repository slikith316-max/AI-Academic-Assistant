import heapq
import itertools

from co2_search import (
    _format_result,
    bfs_search,
    count_matches,
    dfs_search,
    load_knowledge_base,
    tokenize,
)


def heuristic(node, query_tokens):
    """
    Heuristic h(n): number of query keywords NOT matched by this node.
      - h(n) = 0 means this node matches every keyword (goal reached).
      - Larger h(n) means more missing keywords (looks less relevant).
    """
    if not query_tokens:
        return 0
    matched = count_matches(node, query_tokens)
    return len(query_tokens) - matched


def astar_search(kb, query, start_id=None):
    """
    A* Search guided by f(n) = g(n) + h(n):
      - g(n): path cost (number of hops from start_node)
      - h(n): heuristic estimate (unmatched query keywords)
    """
    nodes = kb["nodes"]
    start_id = start_id or kb["start_node"]
    query_tokens = tokenize(query)

    counter = itertools.count()  # Breaks exact ties cleanly in FIFO order
    start_h = heuristic(nodes[start_id], query_tokens)

    # Priority queue items: (f, h, g, order, node_id, path)
    open_heap = [(start_h, start_h, 0, next(counter), start_id, [start_id])]
    best_g = {start_id: 0}
    visited_order = []
    trace = []

    best = {"node_id": None, "matches": 0, "path": [], "f": float("inf")}

    while open_heap:
        f, h, g, _, current_id, path = heapq.heappop(open_heap)

        # Skip stale entries if a shorter path to this node was already found
        if g > best_g.get(current_id, float("inf")):
            continue

        current_node = nodes[current_id]
        visited_order.append(current_id)

        matches = len(query_tokens) - h
        trace.append({
            "step": len(visited_order),
            "node": current_id,
            "g": g,
            "h": h,
            "f": f,
            "matched": matches,
        })

        if matches > best["matches"] or (matches == best["matches"] and f < best["f"]):
            best = {"node_id": current_id, "matches": matches, "path": path, "f": f}

        # Goal test: h(n) == 0 means all query keywords are satisfied
        if query_tokens and h == 0:
            result = _format_result(
                "A*", query, query_tokens, "exact",
                current_id, nodes, path, visited_order
            )
            result["final_cost_f"] = f
            result["trace"] = trace
            return result

        # Expand connected neighbors with unit step cost = 1
        for neighbor_id in current_node.get("neighbors", []):
            if neighbor_id not in nodes:
                continue
            tentative_g = g + 1
            if tentative_g < best_g.get(neighbor_id, float("inf")):
                best_g[neighbor_id] = tentative_g
                neighbor_h = heuristic(nodes[neighbor_id], query_tokens)
                neighbor_f = tentative_g + neighbor_h
                heapq.heappush(
                    open_heap,
                    (neighbor_f, neighbor_h, tentative_g, next(counter), neighbor_id, path + [neighbor_id]),
                )

    match_type = "partial" if best["matches"] > 0 else "none"
    result = _format_result(
        "A*", query, query_tokens, match_type,
        best["node_id"], nodes, best["path"], visited_order
    )
    result["final_cost_f"] = best["f"] if best["f"] != float("inf") else None
    result["trace"] = trace
    return result


if __name__ == "__main__":
    kb = load_knowledge_base()
    test_queries = [
        "attendance shortage medical condonation",
        "exam revaluation photocopy",
        "hostel furnished rooms",
        "what is the minimum attendance rule",
    ]

    print(f"{'Query':<42} | {'BFS':>4} | {'DFS':>4} | {'A*':>4} | {'Match'}")
    print("-" * 82)

    for q in test_queries:
        r_bfs = bfs_search(kb, q)
        r_dfs = dfs_search(kb, q)
        r_ast = astar_search(kb, q)
        print(
            f"{q:<42} | {r_bfs['nodes_explored']:>4} | {r_dfs['nodes_explored']:>4} | "
            f"{r_ast['nodes_explored']:>4} | {r_ast['node_id']} ({r_ast['match_type']})"
        )

    print("\nDetailed A* Step-by-Step Trace for Query 1:")
    sample = astar_search(kb, test_queries[0])
    for step in sample["trace"]:
        print(
            f"  Step {step['step']}: node={step['node']:<18} "
            f"g={step['g']}  h={step['h']}  f={step['f']}  matched={step['matched']}/{len(sample['query_tokens'])}"
        )
    print(f"\nAnswer ({sample['title']}): {sample['summary']}")