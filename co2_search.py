import json
import re
from collections import deque
from pathlib import Path

# Common filler words we ignore when matching a student's question
STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "in", "on", "at", "of",
    "to", "for", "with", "and", "or", "by", "from", "about", "what", "when",
    "where", "who", "how", "why", "can", "could", "should", "do", "does",
    "did", "my", "me", "i", "you", "your", "tell", "give", "get", "please",
    "want", "need", "know",
    "policy", "policies", "info", "information", "detail", "details",
    "already", "remaining", "next", "follow", "check", "using",
}


def load_knowledge_base(kb_path="knowledge_base.json"):
    """Load the shared JSON knowledge base from disk."""
    path = Path(kb_path)
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def tokenize(text):
    """Turn a sentence into a set of meaningful lowercase keywords."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    filtered = {w for w in words if w not in STOPWORDS}
    # If the user typed only stopwords, fall back to raw words
    return filtered if filtered else set(words)


def get_node_tokens(node):
    """Combine a node's title, keywords, and summary into a token set."""
    combined = " ".join([
        node.get("title", ""),
        " ".join(node.get("keywords", [])),
        node.get("summary", ""),
    ])
    return set(re.findall(r"[a-z0-9]+", combined.lower()))


def count_matches(node, query_tokens):
    """Count how many query keywords appear inside this node."""
    return len(query_tokens & get_node_tokens(node))


def _format_result(algorithm, query, query_tokens, match_type, node_id, nodes, path, visited_order):
    """Standardize the output dict so BFS, DFS, and A* are easy to compare."""
    node = nodes.get(node_id) if node_id else None
    return {
        "algorithm": algorithm,
        "query": query,
        "query_tokens": sorted(query_tokens),
        "found": node is not None and match_type != "none",
        "match_type": match_type,
        "node_id": node_id,
        "title": node["title"] if node else None,
        "summary": node["summary"] if node else None,
        "path": path,
        "visited_order": visited_order,
        "nodes_explored": len(visited_order),
    }


def bfs_search(kb, query, start_id=None):
    """
    Breadth-First Search (BFS) using a FIFO queue.
    Explores the knowledge graph level by level (depth 0, depth 1, depth 2...).
    """
    nodes = kb["nodes"]
    start_id = start_id or kb["start_node"]
    query_tokens = tokenize(query)

    queue = deque([(start_id, [start_id])])
    visited = {start_id}
    visited_order = []

    best = {"node_id": None, "matches": 0, "path": []}

    while queue:
        current_id, path = queue.popleft()
        current_node = nodes[current_id]
        visited_order.append(current_id)

        matches = count_matches(current_node, query_tokens)
        if matches > best["matches"]:
            best = {"node_id": current_id, "matches": matches, "path": path}

        # Goal test: every keyword in the query matched this node
        if query_tokens and matches == len(query_tokens):
            return _format_result(
                "BFS", query, query_tokens, "exact",
                current_id, nodes, path, visited_order
            )

        for neighbor_id in current_node.get("neighbors", []):
            if neighbor_id not in visited and neighbor_id in nodes:
                visited.add(neighbor_id)
                queue.append((neighbor_id, path + [neighbor_id]))

    # If no node matched 100% of keywords, return the closest partial match
    match_type = "partial" if best["matches"] > 0 else "none"
    return _format_result(
        "BFS", query, query_tokens, match_type,
        best["node_id"], nodes, best["path"], visited_order
    )


def dfs_search(kb, query, start_id=None):
    """
    Depth-First Search (DFS) using a LIFO stack.
    Explores each branch all the way to its leaves before backtracking.
    """
    nodes = kb["nodes"]
    start_id = start_id or kb["start_node"]
    query_tokens = tokenize(query)

    stack = [(start_id, [start_id])]
    visited = set()
    visited_order = []

    best = {"node_id": None, "matches": 0, "path": []}

    while stack:
        current_id, path = stack.pop()
        if current_id in visited:
            continue

        visited.add(current_id)
        current_node = nodes[current_id]
        visited_order.append(current_id)

        matches = count_matches(current_node, query_tokens)
        if matches > best["matches"]:
            best = {"node_id": current_id, "matches": matches, "path": path}

        # Goal test: every keyword in the query matched this node
        if query_tokens and matches == len(query_tokens):
            return _format_result(
                "DFS", query, query_tokens, "exact",
                current_id, nodes, path, visited_order
            )

        # Push neighbors in reverse so left-to-right children are visited first
        for neighbor_id in reversed(current_node.get("neighbors", [])):
            if neighbor_id not in visited and neighbor_id in nodes:
                stack.append((neighbor_id, path + [neighbor_id]))

    match_type = "partial" if best["matches"] > 0 else "none"
    return _format_result(
        "DFS", query, query_tokens, match_type,
        best["node_id"], nodes, best["path"], visited_order
    )


if __name__ == "__main__":
    kb = load_knowledge_base()
    sample_queries = [
        "attendance shortage medical condonation",
        "exam revaluation photocopy",
        "hostel furnished rooms",
    ]

    for q in sample_queries:
        print("=" * 65)
        print(f"QUERY: {q}")
        for fn in (bfs_search, dfs_search):
            res = fn(kb, q)
            print(
                f"  [{res['algorithm']}] Match: {res['node_id']} ({res['match_type']}) | "
                f"Explored: {res['nodes_explored']} nodes | "
                f"Path: {' -> '.join(res['path'])}"
            )