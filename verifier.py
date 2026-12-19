import re

from co2_search import tokenize

NEGATION_WORDS = (
    "not", "no", "never", "cannot", "can't", "doesn't", "don't",
    "isn't", "aren't", "won't", "ineligible", "unable", "barred",
    "without", "unlikely", "denied", "disqualified",
)


def _has_negation_before(text, start_idx, window=45):
    """Check if a negation cue appears shortly before a matched phrase."""
    prefix = text[max(0, start_idx - window):start_idx].lower()
    return any(re.search(rf"\b{re.escape(w)}\b", prefix) for w in NEGATION_WORDS)


def _extract_percentages(text):
    """Extract numeric percentages (supports '85%', '85 percent', '10 percentage points')."""
    matches = re.findall(r"\b(\d{1,3}(?:\.\d+)?)\s*(?:%|percent|percentage)\b", text.lower())
    return {float(m) for m in matches}


def _extract_rupees(text):
    """Extract rupee values (supports 'Rs. 500', 'Rs 1,000', 'INR 500', '₹1000')."""
    matches = re.findall(r"(?:rs\.?|inr|₹)\s*([\d,]+)", text.lower())
    values = set()
    for m in matches:
        clean = m.replace(",", "")
        if clean.isdigit():
            values.add(int(clean))
    return values


def verify_response(
    reply_text,
    kb_text,
    user_text="",
    memory_profile=None,
    reasoning=None,
    planning=None,
    fallback_mode=False,
):
    """
    Innovation 3: Confidence-Based Response Verification & Hallucination Guard.
    Cross-checks an LLM's drafted reply against the grounded KB text, FOL proof, and plan.
    """
    memory_profile = memory_profile or {}
    checks_passed = []
    flags = []

    if fallback_mode:
        return {
            "score": 100,
            "status": "VERIFIED",
            "grounding_overlap_pct": 100.0,
            "checks_passed": [
                "Response generated directly from verified GCEM Knowledge Base / FOL / Planner (offline fallback).",
            ],
            "flags": [],
            "fallback_mode": True,
        }

    reply_low = reply_text.lower()
    kb_low = kb_text.lower()

    # 1. Grounding lexical overlap with retrieved KB / FOL / Plan text
    kb_tokens = tokenize(kb_text)
    reply_tokens = tokenize(reply_text)
    if kb_tokens and reply_tokens:
        overlap = len(reply_tokens & kb_tokens) / min(len(kb_tokens), max(len(reply_tokens), 1))
        overlap_pct = round(min(100.0, overlap * 100.0), 1)
    else:
        overlap_pct = 50.0 if not kb_tokens else 0.0

    score = 55 + round(overlap_pct * 0.35)
    if overlap_pct >= 30:
        checks_passed.append(f"Good lexical grounding with KB context ({overlap_pct}% overlap).")
    elif kb_tokens:
        flags.append(f"Low direct overlap with retrieved KB facts ({overlap_pct}%).")

    # 2. Verify percentage claims (catch wrong attendance/aggregate numbers)
    allowed_pcts = _extract_percentages(kb_text) | _extract_percentages(user_text)
    for k in ("attendance_pct", "aggregate_pct"):
        if isinstance(memory_profile.get(k), (int, float)):
            allowed_pcts.add(float(memory_profile[k]))

    reply_pcts = _extract_percentages(reply_text)
    bad_pcts = sorted(p for p in reply_pcts if p not in allowed_pcts and p != 100.0)
    if bad_pcts:
        score -= 22 * len(bad_pcts)
        formatted = ", ".join(f"{int(p) if p.is_integer() else p}%" for p in bad_pcts)
        flags.append(f"Unsupported percentage claim(s) not in retrieved KB/user context: {formatted}.")
    elif reply_pcts:
        checks_passed.append("All percentage values match verified KB or user-supplied figures.")

    # 3. Verify rupee fee/fine claims
    allowed_rs = _extract_rupees(kb_text) | _extract_rupees(user_text)
    reply_rs = _extract_rupees(reply_text)
    bad_rs = sorted(r for r in reply_rs if r not in allowed_rs)
    if bad_rs:
        score -= 20 * len(bad_rs)
        formatted = ", ".join(f"Rs. {r:,}" for r in bad_rs)
        flags.append(f"Unsupported rupee amount(s) not in retrieved KB: {formatted}.")
    elif reply_rs:
        checks_passed.append("All rupee amounts match verified KB records.")

    # 4. Catch known academic policy contradictions
    # (a) Condonation approval claimed to be automatic
    for m in re.finditer(r"automatically\s+(?:approved|condoned)|approval\s+is\s+automatic", reply_low):
        if not _has_negation_before(reply_low, m.start()):
            score -= 35
            flags.append("Contradiction detected: KB states condonation approval is NOT automatic.")
            break

    # (b) Below 75% claimed eligible / condonable
    for m in re.finditer(r"below\s+75\s*%", reply_low):
        snippet = reply_low[m.end():m.end() + 60]
        if ("eligible" in snippet or "can be condoned" in snippet) and not any(
            neg in snippet for neg in ("not eligible", "ineligible", "cannot", "can't", "not be condoned", "exceeds")
        ):
            score -= 35
            flags.append("Contradiction detected: Attendance below 75% exceeds the 10% condonation limit.")
            break

    # (c) CIE marks claimed to offset attendance shortage
    for m in re.finditer(r"(?:cie|internal)\s+(?:marks\s+)?(?:can|will)\s+(?:offset|compensate|cancel)", reply_low):
        if not _has_negation_before(reply_low, m.start()):
            score -= 30
            flags.append("Contradiction detected: Strong CIE marks cannot offset an attendance shortage.")
            break

    # 5. Consistency with CO4/CO5 FOL reasoning verdict
    if reasoning is not None:
        if reasoning["proved"]:
            checks_passed.append(f"Aligned check run against proved goal: {reasoning['goal']}.")
            score += 10
        else:
            for m in re.finditer(r"\byou\s+are\s+eligible\b|\bis\s+eligible\b", reply_low):
                if not _has_negation_before(reply_low, m.start(), window=25):
                    score -= 30
                    flags.append(f"Logic mismatch: FOL marked {reasoning['goal']} as NOT PROVED, but reply suggests eligibility.")
                    break
            else:
                checks_passed.append(f"Reply is consistent with unproved/DX status for {reasoning['goal']}.")
                score += 10

    # 6. Check step coverage when CO5 planning ran
    if planning and planning.get("found"):
        step_count = len(planning["steps"])
        numbered = len(re.findall(r"(?m)^\s*\d+[\.\)]\s+", reply_text))
        if numbered >= max(1, step_count - 1):
            checks_passed.append(f"Plan structure preserved ({numbered} numbered steps shown).")
            score += 10
        else:
            flags.append(f"Reply may have omitted steps from the {step_count}-step plan.")

    # Check if no contradictions were triggered
    if not any("Contradiction" in f or "Logic mismatch" in f for f in flags):
        checks_passed.append("No policy or logical contradictions detected.")

    score = max(0, min(100, int(score)))
    has_severe = any("Contradiction" in f or "Logic mismatch" in f or "Unsupported" in f for f in flags)

    if score >= 80 and not flags:
        status = "VERIFIED"
    elif score >= 55 and not has_severe:
        status = "CAUTION"
    else:
        status = "LOW CONFIDENCE"

    return {
        "score": score,
        "status": status,
        "grounding_overlap_pct": overlap_pct,
        "checks_passed": checks_passed,
        "flags": flags,
        "fallback_mode": False,
    }


if __name__ == "__main__":
    sample_kb = (
        "Students need a minimum of 85% attendance in each course. A shortage between 75% and below 85% "
        "may be condoned on medical grounds. Approval is not automatic. Strong CIE marks cannot cancel out "
        "an attendance shortage."
    )
    good_reply = (
        "Minimum attendance is 85% per course. Between 75% and below 85%, you may apply for condonation "
        "with a medical certificate, though approval is not automatic."
    )
    bad_reply = (
        "Minimum attendance is 65% and condonation approval is automatic! "
        "Also students below 75% are eligible if they pay Rs. 2500."
    )

    print("GOOD REPLY CHECK:", verify_response(good_reply, sample_kb))
    print("BAD REPLY CHECK :", verify_response(bad_reply, sample_kb))