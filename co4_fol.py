from dataclasses import dataclass
import re

from co2_search import load_knowledge_base


@dataclass(frozen=True)
class Atom:
    """Represents a First-Order Logic predicate atom, e.g., eligible_for_see(S, cs501)."""
    pred: str
    args: tuple

    def __str__(self):
        return f"{self.pred}({', '.join(self.args)})"


@dataclass(frozen=True)
class FOLRule:
    """
    Represents a Horn-clause rule: head :- body[0] & body[1] & ...
    Each rule points back to a node in the shared knowledge_base.json.
    """
    name: str
    head: Atom
    body: tuple
    kb_node: str
    description: str

    def __str__(self):
        body_str = " & ".join(str(b) for b in self.body)
        return f"{self.head} :- {body_str}"


def is_variable(term):
    """Convention: variables start with an uppercase letter (S, C, X); constants are lowercase."""
    return isinstance(term, str) and len(term) > 0 and term[0].isupper()


def parse_atom(text):
    """Parse a string like 'eligible_for_see(S, cs501)' into an Atom object."""
    text = text.strip()
    match = re.fullmatch(r"([a-z][a-z0-9_]*)\s*\(([^()]*)\)", text)
    if not match:
        raise ValueError(f"Invalid FOL atom: {text!r}")
    pred = match.group(1)
    raw_args = match.group(2).strip()
    args = tuple(arg.strip() for arg in raw_args.split(",") if arg.strip())
    return Atom(pred, args)


def substitute(term, theta):
    """Replace variables in a term or Atom using the substitution dictionary theta."""
    if is_variable(term):
        seen = set()
        while term in theta and term not in seen:
            seen.add(term)
            term = theta[term]
        return term
    if isinstance(term, Atom):
        return Atom(term.pred, tuple(substitute(arg, theta) for arg in term.args))
    return term


def occurs_check(var, x, theta):
    """Prevents circular substitutions such as X = f(X) during unification."""
    if var == x:
        return True
    if is_variable(x) and x in theta:
        return occurs_check(var, theta[x], theta)
    if isinstance(x, Atom):
        return any(occurs_check(var, arg, theta) for arg in x.args)
    return False


def unify_var(var, x, theta):
    """Bind a variable to a term x, returning a new substitution dict (or None on conflict)."""
    if var in theta:
        return unify(theta[var], x, theta)
    if is_variable(x) and x in theta:
        return unify(var, theta[x], theta)
    if occurs_check(var, x, theta):
        return None
    new_theta = dict(theta)
    new_theta[var] = x
    return new_theta


def unify(x, y, theta=None):
    """
    Robinson's Unification algorithm.
    Finds a substitution dict theta that makes x and y identical, or returns None if impossible.
    """
    if theta is None:
        theta = {}
    if x == y:
        return dict(theta)
    if is_variable(x):
        return unify_var(x, y, theta)
    if is_variable(y):
        return unify_var(y, x, theta)
    if isinstance(x, Atom) and isinstance(y, Atom):
        if x.pred != y.pred or len(x.args) != len(y.args):
            return None
        current = dict(theta)
        for a, b in zip(x.args, y.args):
            current = unify(a, b, current)
            if current is None:
                return None
        return current
    return None


def standardize_rule(rule, counter_id):
    """
    Rename every variable inside a rule (e.g., S -> S_1) so two rules
    applied during reasoning never accidentally share variable names.
    """
    vars_found = {arg for arg in rule.head.args if is_variable(arg)}
    for atom in rule.body:
        vars_found.update(arg for arg in atom.args if is_variable(arg))

    renaming = {var: f"{var}_{counter_id}" for var in vars_found}
    return FOLRule(
        name=rule.name,
        head=substitute(rule.head, renaming),
        body=tuple(substitute(atom, renaming) for atom in rule.body),
        kb_node=rule.kb_node,
        description=rule.description,
    )


class FOLKnowledgeBase:
    """First-Order Logic facts & rules linked to the shared GCEM knowledge_base.json."""

    def __init__(self, kb_path="knowledge_base.json", kb=None):
        self.kb = kb if kb is not None else load_knowledge_base(kb_path)
        self.nodes = self.kb["nodes"]
        self.facts = []
        self.rules = []

    def add_fact(self, atom_or_str):
        atom = parse_atom(atom_or_str) if isinstance(atom_or_str, str) else atom_or_str
        if atom not in self.facts:
            self.facts.append(atom)

    def add_rule(self, name, head_str, body_strs, kb_node, description):
        if kb_node not in self.nodes:
            raise KeyError(f"KB node {kb_node!r} not found in knowledge_base.json")
        rule = FOLRule(
            name=name,
            head=parse_atom(head_str),
            body=tuple(parse_atom(b) for b in body_strs),
            kb_node=kb_node,
            description=description,
        )
        self.rules.append(rule)

    def get_kb_summary(self, kb_node):
        node = self.nodes.get(kb_node)
        return node["summary"] if node else ""

    def clone(self):
        """Return a copy so live user queries can add temporary facts safely."""
        copy_kb = FOLKnowledgeBase(kb=self.kb)
        copy_kb.facts = list(self.facts)
        copy_kb.rules = list(self.rules)
        return copy_kb


def build_default_fol_kb(kb_path="knowledge_base.json"):
    """Build the GCEM academic FOL knowledge base with rules + sample students."""
    fol = FOLKnowledgeBase(kb_path=kb_path)

    # --- RULES (mapped directly to nodes inside knowledge_base.json) ---
    fol.add_rule(
        "R1_attendance_direct",
        "attendance_ok(S, C)",
        ["attendance_ge_85(S, C)"],
        kb_node="attendance",
        description="Minimum 85% attendance in course C satisfies attendance.",
    )
    fol.add_rule(
        "R2_condonation_medical",
        "valid_condonation_reason(S, medical)",
        ["has_valid_ground(S, medical)", "has_document(S, medical_certificate)"],
        kb_node="condonation",
        description="Documented medical grounds qualify as a condonation reason.",
    )
    fol.add_rule(
        "R3_condonation_nss_ncc",
        "valid_condonation_reason(S, nss_ncc)",
        ["has_valid_ground(S, nss_ncc)", "has_document(S, activity_certificate)"],
        kb_node="condonation",
        description="Documented NSS/NCC participation qualifies as a condonation reason.",
    )
    fol.add_rule(
        "R4_condonation_sports_cultural",
        "valid_condonation_reason(S, sports_cultural)",
        ["has_valid_ground(S, sports_cultural)", "has_document(S, activity_certificate)"],
        kb_node="condonation",
        description="Documented university sports/cultural events qualify for condonation.",
    )
    fol.add_rule(
        "R5_condonation_eligible",
        "condonation_eligible(S, C)",
        [
            "attendance_75_to_84(S, C)",
            "valid_condonation_reason(S, R)",
            "submitted_before_sem_end(S, C)",
            "principal_recommended(S, C)",
        ],
        kb_node="condonation",
        description="75% to below 85% shortage may be condoned with valid reason, timely submission, and Principal recommendation.",
    )
    fol.add_rule(
        "R6_attendance_condoned",
        "attendance_ok(S, C)",
        ["condonation_eligible(S, C)"],
        kb_node="condonation",
        description="Approved condonation satisfies the attendance requirement.",
    )
    fol.add_rule(
        "R7_eligible_for_see",
        "eligible_for_see(S, C)",
        [
            "student(S)",
            "enrolled(S, C)",
            "attendance_ok(S, C)",
            "lab_attendance_ok(S, C)",
            "cie_passed(S, C)",
        ],
        kb_node="exams",
        description="SEE eligibility requires theory attendance, lab attendance, and CIE requirements.",
    )
    fol.add_rule(
        "R8_nsar_dx",
        "ineligible_nsar_dx(S, C)",
        ["student(S)", "enrolled(S, C)", "attendance_below_75(S, C)"],
        kb_node="nsar_dx_grade",
        description="Below 75% attendance exceeds the condonation limit (DX grade / NSAR).",
    )
    fol.add_rule(
        "R9_must_repeat",
        "must_repeat_course(S, C)",
        ["ineligible_nsar_dx(S, C)"],
        kb_node="nsar_dx_grade",
        description="Students with DX/NSAR status must repeat the course when offered again.",
    )
    fol.add_rule(
        "R10_pcm_qualified",
        "pcm_qualified(A)",
        [
            "passed_puc(A)",
            "studied(A, physics)",
            "studied(A, mathematics)",
            "studied_optional_science(A)",
        ],
        kb_node="eligibility",
        description="B.E. candidates need 2nd PUC/12th with Physics, Mathematics, and an approved optional subject.",
    )
    fol.add_rule(
        "R11_admission_general",
        "eligible_for_admission(A)",
        ["applicant(A)", "pcm_qualified(A)", "aggregate_ge_45(A)", "qualified_entrance(A, E)"],
        kb_node="eligibility",
        description="General category requires at least 45% aggregate and CET/COMEDK/JEE qualification.",
    )
    fol.add_rule(
        "R12_admission_reserved",
        "eligible_for_admission(A)",
        [
            "applicant(A)",
            "pcm_qualified(A)",
            "reserved_category(A)",
            "aggregate_ge_40(A)",
            "qualified_entrance(A, E)",
        ],
        kb_node="eligibility",
        description="Karnataka SC/ST/OBC candidates require at least 40% aggregate and CET/COMEDK/JEE qualification.",
    )

    # --- SAMPLE FACTS (demonstrate every branch of the rules) ---
    sample_facts = [
        # Rahul: 85%+ attendance, lab OK, CIE passed -> directly eligible
        "student(rahul)",
        "enrolled(rahul, cs501)",
        "attendance_ge_85(rahul, cs501)",
        "lab_attendance_ok(rahul, cs501)",
        "cie_passed(rahul, cs501)",
        # Ananya: 79% attendance + medical certificate + Principal recommendation -> condoned
        "student(ananya)",
        "enrolled(ananya, cs501)",
        "attendance_75_to_84(ananya, cs501)",
        "has_valid_ground(ananya, medical)",
        "has_document(ananya, medical_certificate)",
        "submitted_before_sem_end(ananya, cs501)",
        "principal_recommended(ananya, cs501)",
        "lab_attendance_ok(ananya, cs501)",
        "cie_passed(ananya, cs501)",
        # Kiran: below 75% attendance even with CIE passed -> DX/NSAR, must repeat
        "student(kiran)",
        "enrolled(kiran, cs501)",
        "attendance_below_75(kiran, cs501)",
        "cie_passed(kiran, cs501)",
        # Arjun: Karnataka reserved-category applicant with 42% aggregate -> eligible via R12
        "applicant(arjun)",
        "passed_puc(arjun)",
        "studied(arjun, physics)",
        "studied(arjun, mathematics)",
        "studied_optional_science(arjun)",
        "reserved_category(arjun)",
        "aggregate_ge_40(arjun)",
        "qualified_entrance(arjun, kcet)",
    ]
    for f in sample_facts:
        fol.add_fact(f)

    return fol


if __name__ == "__main__":
    fol = build_default_fol_kb()
    print(f"Loaded FOL Knowledge Base: {len(fol.facts)} facts, {len(fol.rules)} rules")
    print("All rules verified against knowledge_base.json nodes.\n")

    print("Sample Rules:")
    for rule in fol.rules[:4]:
        print(f"  [{rule.name}] {rule}  (KB node: {rule.kb_node})")

    print("\nUnification Tests:")
    tests = [
        ("eligible_for_see(S, cs501)", "eligible_for_see(rahul, C)"),
        ("enrolled(rahul, cs501)", "enrolled(ananya, C)"),
        ("pair(X, X)", "pair(rahul, Y)"),
        ("pair(X, X)", "pair(rahul, ananya)"),
    ]
    for left, right in tests:
        res = unify(parse_atom(left), parse_atom(right))
        print(f"  unify({left}, {right})  =>  {res}")