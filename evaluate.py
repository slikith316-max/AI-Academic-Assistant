from co1_agent import AcademicAgent
from co2_search import bfs_search, dfs_search, load_knowledge_base
from co3_astar import astar_search
from verifier import verify_response


def benchmark_search(kb):
    print("=" * 78)
    print("1. CO2 vs CO3 SEARCH BENCHMARK (BFS vs DFS vs A*)")
    print("=" * 78)

    queries = [
        "minimum attendance rule and condonation policy",
        "attendance shortage medical condonation",
        "exam revaluation photocopy",
        "hostel furnished rooms",
        "campus cell phone fine",
        "below 75 nsar dx grade",
        "admission eligibility puc physics mathematics",
        "grievance redressal anti ragging contact",
    ]

    print(f"{'Query':<47} | {'BFS':>4} | {'DFS':>4} | {'A*':>4} | {'Match'}")
    print("-" * 78)

    bfs_total = dfs_total = astar_total = 0
    for q in queries:
        r_bfs = bfs_search(kb, q)
        r_dfs = dfs_search(kb, q)
        r_ast = astar_search(kb, q)
        bfs_total += r_bfs["nodes_explored"]
        dfs_total += r_dfs["nodes_explored"]
        astar_total += r_ast["nodes_explored"]
        print(
            f"{q:<47} | {r_bfs['nodes_explored']:>4} | {r_dfs['nodes_explored']:>4} | "
            f"{r_ast['nodes_explored']:>4} | {r_ast['node_id']}"
        )

    n = len(queries)
    vs_bfs = (1 - astar_total / bfs_total) * 100
    vs_dfs = (1 - astar_total / dfs_total) * 100
    print("-" * 78)
    print(
        f"{'AVERAGE NODES EXPLORED':<47} | {bfs_total/n:>4.1f} | {dfs_total/n:>4.1f} | "
        f"{astar_total/n:>4.1f} |"
    )
    print(f"A* Efficiency Gain: {vs_bfs:.1f}% fewer nodes than BFS | {vs_dfs:.1f}% fewer nodes than DFS\n")


def benchmark_intents(agent):
    print("=" * 78)
    print("2. MULTI-CATEGORY QUERY ROUTING & LOGIC TEST (CO1, CO4, CO5)")
    print("=" * 78)

    cases = [
        ("Greeting", "Hello!", "greeting"),
        ("KB Search", "What is the minimum attendance rule?", "search"),
        ("FOL Open Query", "Who is eligible for SEE in cs501?", "fol_reasoning"),
        ("FOL Negative DX", "Why is Kiran not eligible for SEE in cs501?", "fol_reasoning"),
        ("FOL Admission", "Is Arjun eligible for admission?", "fol_reasoning"),
        ("Dynamic Attendance", "My attendance is 79% and I have a medical certificate. Am I eligible for the exam?", "fol_reasoning"),
        ("Adaptive Planning", "I already checked results and applied on the portal. What are the remaining revaluation steps?", "planning"),
        ("Privacy + Search", "My USN is 1GD23CS045, phone 9876543210, email student@example.com. What is the hostel info?", "search"),
        ("Out-of-Domain", "What is the weather on Mars?", "search"),
    ]

    passed = 0
    for idx, (cat, query, expected) in enumerate(cases, start=1):
        sid = f"eval_intent_{idx}"
        turn = agent.process(query, sid)
        ok = turn["intent"] == expected
        if cat == "Out-of-Domain":
            ok = ok and not turn["search"]["astar"]["found"]
        if cat == "Privacy + Search":
            ok = ok and len(turn["redactions"]) == 3
        if cat == "FOL Open Query":
            ok = ok and turn["reasoning"]["proved"] and len(turn["reasoning"]["bindings"]) == 2
        if cat == "FOL Admission":
            ok = ok and turn["reasoning"]["proved"]
        if cat == "Adaptive Planning":
            ok = ok and len(turn["planning"]["steps"]) == 2
        passed += int(ok)
        mark = "PASS" if ok else "FAIL"
        print(f"  [{mark}] {cat:<20} | intent={turn['intent']:<14} | expected={expected}")
        agent.reset_session(sid)

    print(f"Routing & Logic Suite: {passed}/{len(cases)} passed ({passed/len(cases)*100:.1f}%)\n")


def benchmark_privacy(agent):
    print("=" * 78)
    print("3. INNOVATION 1: PRIVACY-AWARE PII REDACTION TEST")
    print("=" * 78)

    tests = [
        ("USN + Phone + Email", "USN 1GD23CS045, phone 9876543210, email student@example.com", 3),
        ("Public College Email", "What is the email gcem@gopalancolleges.com?", 0),
        ("12-digit ID/Aadhaar", "My ID number is 1234 5678 9012 for verification", 1),
        ("No PII query", "Tell me about hostel facilities and scholarships", 0),
    ]

    passed = 0
    for label, text, expected_count in tests:
        redacted, found = agent.redact_pii(text)
        ok = len(found) == expected_count
        passed += int(ok)
        print(f"  [{'PASS' if ok else 'FAIL'}] {label:<22} | masked={len(found)} (expected {expected_count}) | out={redacted}")
    print(f"Privacy Redaction Accuracy: {passed}/{len(tests)} passed\n")


def benchmark_memory(agent):
    print("=" * 78)
    print("4. INNOVATION 2: CONTEXT-AWARE MEMORY COMPACTION (6-TURN SESSION)")
    print("=" * 78)

    sid = "eval_memory"
    agent.reset_session(sid)
    dialogue = [
        "What is the minimum attendance rule in each course?",
        "My attendance is 79% in CS501 and I have a medical certificate.",
        "What documents are required for attendance shortage condonation?",
        "What steps should I follow next to apply for condonation?",
        "Also tell me the exam revaluation process and photocopy workflow.",
        "I already checked results and applied on the portal. What steps remain?",
    ]

    last_stats = None
    for idx, msg in enumerate(dialogue, start=1):
        turn = agent.process(msg, sid)
        st = turn["compaction"]
        last_stats = st
        agent.record_turn(sid, turn["redacted_query"], turn["fallback_reply"])
        print(
            f"  Turn {idx}: kept {st['sent_turns']:>2}/{st['raw_turns']:>2} msgs | "
            f"raw={st['raw_chars']:>4} chars -> compacted={st['compacted_chars']:>4} chars | "
            f"saved={st['saved_pct']:>5.1f}% (~{st['est_tokens_saved']} tokens)"
        )

    print(f"Final Turn Savings: {last_stats['saved_pct']:.1f}% smaller than sending full history\n")
    agent.reset_session(sid)


def benchmark_verifier():
    print("=" * 78)
    print("5. INNOVATION 3: VERIFICATION GUARD (FAITHFUL vs HALLUCINATED DRAFTS)")
    print("=" * 78)

    kb_ref = (
        "Students need a minimum of 85% attendance in each course separately. "
        "A shortage between 75% and below 85% may be condoned on medical grounds. "
        "Approval is not automatic. Below 75% exceeds the 10% condonation limit "
        "(DX grade / NSAR). Strong CIE marks cannot cancel out an attendance shortage."
    )

    drafts = [
        ("Faithful attendance rule", False, "Minimum attendance is 85% in each course. A shortage between 75% and below 85% may be condoned on medical grounds, though approval is not automatic.", None),
        ("Hallucinated 65% + auto", True, "Minimum attendance is 65% and condonation approval is automatic for everyone.", None),
        ("Hallucinated fee + <75%", True, "Students below 75% are eligible if they pay Rs. 2,500 at the counter.", None),
        ("Contradiction: CIE offset", True, "Strong CIE marks can offset an attendance shortage easily.", None),
        ("Faithful Kiran DX check", False, "Kiran is not eligible for SEE because attendance is below 75%, so Kiran must repeat the course.", {"goal": "eligible_for_see(kiran, cs501)", "proved": False}),
        ("Logic mismatch: Kiran", True, "Yes, Kiran is eligible for the exam this semester.", {"goal": "eligible_for_see(kiran, cs501)", "proved": False}),
    ]

    caught = total_hal = false_pos = total_ok = 0
    for label, is_hallucination, reply, reasoning in drafts:
        res = verify_response(reply, kb_ref, reasoning=reasoning)
        flagged = res["status"] != "VERIFIED"
        if is_hallucination:
            total_hal += 1
            if flagged:
                caught += 1
        else:
            total_ok += 1
            if flagged:
                false_pos += 1
        print(
            f"  {label:<27} | type={'HALLUC.' if is_hallucination else 'FAITHFUL':<8} | "
            f"status={res['status']:<14} | score={res['score']:>3}%"
        )

    print(
        f"Summary: Caught {caught}/{total_hal} hallucinated drafts "
        f"({caught/total_hal*100:.0f}% detection) | False positives: {false_pos}/{total_ok}\n"
    )
    print("Note: Section 5 tests deterministic rule/claim detection on labeled synthetic drafts.")


if __name__ == "__main__":
    kb = load_knowledge_base("knowledge_base.json")
    agent = AcademicAgent("knowledge_base.json")
    benchmark_search(kb)
    benchmark_intents(agent)
    benchmark_privacy(agent)
    benchmark_memory(agent)
    benchmark_verifier()