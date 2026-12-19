from collections import deque
from dataclasses import dataclass
import itertools

from co2_search import load_knowledge_base
from co4_fol import (
    build_default_fol_kb,
    is_variable,
    parse_atom,
    standardize_rule,
    substitute,
    unify,
)


def _collect_variables(atom):
    """Return all variable names appearing inside an Atom."""
    return {arg for arg in atom.args if is_variable(arg)}


def backward_chain(fol_kb, goal_atom_or_str, max_depth=8, max_solutions=10):
    """
    Goal-driven Backward Chaining (FOL-BC-ASK) using unification from co4_fol.py.
    Returns proof trees and variable bindings for every matching solution.
    """
    goal = parse_atom(goal_atom_or_str) if isinstance(goal_atom_or_str, str) else goal_atom_or_str
    query_vars = sorted(_collect_variables(goal))
    counter = itertools.count(1)

    def fol_bc_or(current_goal, theta, depth, visited):
        if depth > max_depth:
            return
        sub_goal = substitute(current_goal, theta)
        sub_goal_key = str(sub_goal)
        if sub_goal_key in visited:
            return
        next_visited = visited | {sub_goal_key}

        # 1. Try unifying directly with known facts
        for fact in fol_kb.facts:
            new_theta = unify(current_goal, fact, theta)
            if new_theta is not None:
                yield (
                    new_theta,
                    {
                        "goal": str(substitute(current_goal, new_theta)),
                        "type": "FACT",
                        "matched": str(fact),
                        "children": [],
                    },
                )

        # 2. Try unifying with rule heads and proving every sub-goal in the body
        for rule in fol_kb.rules:
            std_rule = standardize_rule(rule, next(counter))
            rule_theta = unify(std_rule.head, current_goal, theta)
            if rule_theta is not None:
                for final_theta, child_proofs in fol_bc_and(
                    list(std_rule.body), rule_theta, depth + 1, next_visited
                ):
                    yield (
                        final_theta,
                        {
                            "goal": str(substitute(current_goal, final_theta)),
                            "type": "RULE",
                            "rule": std_rule.name,
                            "kb_node": std_rule.kb_node,
                            "description": std_rule.description,
                            "children": child_proofs,
                        },
                    )

    def fol_bc_and(goals, theta, depth, visited):
        if theta is None:
            return
        if not goals:
            yield (theta, [])
            return
        first, rest = goals[0], goals[1:]
        for theta1, first_proof in fol_bc_or(substitute(first, theta), theta, depth, visited):
            for theta2, rest_proofs in fol_bc_and(rest, theta1, depth, visited):
                yield (theta2, [first_proof] + rest_proofs)

    solutions = []
    seen_bindings = set()
    for theta, proof in fol_bc_or(goal, {}, 0, frozenset()):
        bindings = {var: substitute(var, theta) for var in query_vars}
        binding_key = tuple(sorted(bindings.items()))
        if binding_key not in seen_bindings:
            seen_bindings.add(binding_key)
            solutions.append({"bindings": bindings, "proof": proof})
            if len(solutions) >= max_solutions:
                break

    return {
        "query": str(goal),
        "proved": len(solutions) > 0,
        "solutions": solutions,
    }


def format_proof(node, indent=0):
    """Turn a proof dictionary into readable indented lines for CLI or web display."""
    pad = "  " * indent
    if node["type"] == "FACT":
        return [f"{pad}[FACT] {node['goal']}"]

    lines = [f"{pad}[RULE {node['rule']} | KB: {node['kb_node']}] {node['goal']}"]
    for child in node["children"]:
        lines.extend(format_proof(child, indent + 1))
    return lines


# ==============================================================================
# Multi-Step STRIPS-Style Action Planner (BFS over states)
# ==============================================================================

@dataclass(frozen=True)
class PlanAction:
    name: str
    description: str
    preconditions: frozenset
    effects: frozenset
    kb_node: str


WORKFLOWS = {
    "condonation": {
        "title": "Attendance Shortage Condonation Process",
        "goal_state": frozenset({"condonation_processed"}),
        "actions": [
            PlanAction(
                name="obtain_valid_certificate",
                description="Collect valid supporting proof (medical certificate, NSS/NCC, sports, or cultural event certificate).",
                preconditions=frozenset(),
                effects=frozenset({"has_certificate"}),
                kb_node="condonation",
            ),
            PlanAction(
                name="collect_attendance_report",
                description="Obtain your subject-wise attendance statement showing attendance between 75% and below 85%.",
                preconditions=frozenset(),
                effects=frozenset({"has_attendance_report"}),
                kb_node="condonation",
            ),
            PlanAction(
                name="submit_condonation_form",
                description="Submit the condonation application with certificates and attendance report before semester end.",
                preconditions=frozenset({"has_certificate", "has_attendance_report"}),
                effects=frozenset({"form_submitted"}),
                kb_node="condonation",
            ),
            PlanAction(
                name="get_principal_recommendation",
                description="Route the completed application for the Principal's recommendation.",
                preconditions=frozenset({"form_submitted"}),
                effects=frozenset({"principal_recommended"}),
                kb_node="condonation",
            ),
            PlanAction(
                name="receive_condonation_decision",
                description="Follow up for the official decision (approval is not automatic—verify with your department).",
                preconditions=frozenset({"principal_recommended"}),
                effects=frozenset({"condonation_processed"}),
                kb_node="condonation",
            ),
        ],
    },
    "revaluation": {
        "title": "Revaluation & Answer-Script Photocopy Process",
        "goal_state": frozenset({"revaluation_submitted"}),
        "actions": [
            PlanAction(
                name="check_published_results",
                description="Check your published SEE results and identify the subject codes for photocopy or revaluation.",
                preconditions=frozenset(),
                effects=frozenset({"results_checked"}),
                kb_node="revaluation",
            ),
            PlanAction(
                name="apply_on_exam_portal",
                description="Log in to the exam portal and submit your photocopy/revaluation request.",
                preconditions=frozenset({"results_checked"}),
                effects=frozenset({"portal_application_created"}),
                kb_node="revaluation",
            ),
            PlanAction(
                name="pay_prescribed_fee",
                description="Pay the prescribed fee and save the payment receipt [verify exact autonomous fee with Exam Cell].",
                preconditions=frozenset({"portal_application_created"}),
                effects=frozenset({"fee_paid"}),
                kb_node="revaluation",
            ),
            PlanAction(
                name="submit_before_deadline",
                description="Confirm final submission before the notified deadline [verify dates with GCEM Exam Cell].",
                preconditions=frozenset({"fee_paid"}),
                effects=frozenset({"revaluation_submitted"}),
                kb_node="revaluation",
            ),
        ],
    },
    "admission": {
        "title": "GCEM B.E. Admission Checklist",
        "goal_state": frozenset({"admission_submitted"}),
        "actions": [
            PlanAction(
                name="verify_puc_eligibility",
                description="Confirm 2nd PUC/12th pass with Physics, Math, optional subject, and 45% aggregate (40% Karnataka SC/ST/OBC).",
                preconditions=frozenset(),
                effects=frozenset({"eligibility_checked"}),
                kb_node="eligibility",
            ),
            PlanAction(
                name="qualify_entrance_or_quota",
                description="Choose your admission pathway (KEA/KCET government quota or direct institutional/management quota).",
                preconditions=frozenset({"eligibility_checked"}),
                effects=frozenset({"seat_pathway_selected"}),
                kb_node="admissions",
            ),
            PlanAction(
                name="prepare_original_documents",
                description="Gather originals: CET/COMEDK order & result, 10th/12th marks cards, TC, Study/Conduct, Caste/Income/Migration (if applicable), Aadhaar copy, and photos.",
                preconditions=frozenset({"seat_pathway_selected"}),
                effects=frozenset({"originals_ready"}),
                kb_node="admission_documents",
            ),
            PlanAction(
                name="prepare_copies_and_scans",
                description="Prepare 2 xerox sets of all documents and JPG scans under 500 KB.",
                preconditions=frozenset({"originals_ready"}),
                effects=frozenset({"copies_and_scans_ready"}),
                kb_node="admission_documents",
            ),
            PlanAction(
                name="submit_admission_application",
                description="Submit documents and the admission application form (published form fee: Rs. 500 via office or DD).",
                preconditions=frozenset({"copies_and_scans_ready"}),
                effects=frozenset({"admission_submitted"}),
                kb_node="admissions",
            ),
        ],
    },
}


def plan_workflow(workflow_name, initial_state=None, kb=None):
    """
    Forward state-space BFS planner.
    Finds the shortest valid step-by-step action sequence to reach the workflow goal,
    automatically skipping steps whose effects are already in initial_state.
    """
    if workflow_name not in WORKFLOWS:
        return {"found": False, "error": f"Unknown workflow: {workflow_name}"}

    workflow = WORKFLOWS[workflow_name]
    kb = kb if kb is not None else load_knowledge_base()
    start_state = frozenset(initial_state or set())
    goal_state = workflow["goal_state"]
    actions = workflow["actions"]

    queue = deque([(start_state, [])])
    visited = {start_state}
    states_explored = 0

    while queue:
        state, plan_so_far = queue.popleft()
        states_explored += 1

        if goal_state.issubset(state):
            return {
                "found": True,
                "workflow": workflow_name,
                "title": workflow["title"],
                "initial_state": sorted(start_state),
                "goal_state": sorted(goal_state),
                "states_explored": states_explored,
                "steps": [
                    {
                        "step": i + 1,
                        "action": act.name,
                        "description": act.description,
                        "kb_node": act.kb_node,
                    }
                    for i, act in enumerate(plan_so_far)
                ],
                "kb_reference": kb["nodes"].get(actions[-1].kb_node, {}).get("summary", ""),
            }

        for act in actions:
            if act.preconditions.issubset(state) and not act.effects.issubset(state):
                next_state = state | act.effects
                if next_state not in visited:
                    visited.add(next_state)
                    queue.append((next_state, plan_so_far + [act]))

    return {"found": False, "workflow": workflow_name, "error": "No valid plan found."}


if __name__ == "__main__":
    fol = build_default_fol_kb()

    print("=" * 68)
    print("CO5 PART A: BACKWARD CHAINING (LOGICAL REASONING)")
    print("=" * 68)

    queries = [
        "eligible_for_see(ananya, cs501)",
        "eligible_for_see(kiran, cs501)",
        "must_repeat_course(kiran, cs501)",
        "eligible_for_see(S, cs501)",
        "eligible_for_admission(arjun)",
    ]

    for q in queries:
        res = backward_chain(fol, q)
        status = "PROVED" if res["proved"] else "NOT PROVED"
        print(f"\nQuery: {q}  =>  {status} ({len(res['solutions'])} solution(s))")
        for idx, sol in enumerate(res["solutions"], start=1):
            if sol["bindings"]:
                print(f"  Solution {idx} bindings: {sol['bindings']}")
            for line in format_proof(sol["proof"], indent=2):
                print(line)

    print("\n" + "=" * 68)
    print("CO5 PART B: MULTI-STEP PLANNING (STRIPS + BFS)")
    print("=" * 68)

    plan_demos = [
        ("condonation", set()),
        ("revaluation", {"results_checked", "portal_application_created"}),
    ]
    for wf, init in plan_demos:
        plan = plan_workflow(wf, initial_state=init)
        init_label = ", ".join(plan["initial_state"]) if plan["initial_state"] else "none"
        print(f"\nPlan: {plan['title']}  (Already done: {init_label} | States explored: {plan['states_explored']})")
        for step in plan["steps"]:
            print(f"  {step['step']}. {step['description']}  [{step['action']}]")