import json
import re

from co2_search import bfs_search, count_matches, dfs_search, load_knowledge_base
from co3_astar import astar_search
from co4_fol import build_default_fol_kb
from co5_reason_plan import backward_chain, format_proof, plan_workflow

# Public college contact email stays unmasked so users can ask about it
PUBLIC_EMAILS = {"gcem@gopalancolleges.com"}

MAX_RECENT_TURNS = 4  # Keep last 2 user+assistant pairs verbatim


class AcademicAgent:
    """
    CO1 Intelligent Agent orchestrating:
      - Privacy-aware PII redaction (Innovation 1)
      - Context-aware memory compaction (Innovation 2)
      - Intent detection & routing to CO2/CO3 search, CO4/CO5 FOL reasoning, and CO5 planning
    """

    def __init__(self, kb_path="knowledge_base.json"):
        self.kb = load_knowledge_base(kb_path)
        self.base_fol = build_default_fol_kb(kb_path)
        self.sessions = {}  # session_id -> {"history": [...], "profile": {...}}

    def get_session(self, session_id):
        if session_id not in self.sessions:
            self.sessions[session_id] = {
                "history": [],
                "profile": {
                    "done_steps": [],
                    "last_topic": None,
                    "last_workflow": None,
                },
            }
        return self.sessions[session_id]

    def reset_session(self, session_id):
        self.sessions.pop(session_id, None)

    def record_turn(self, session_id, redacted_user_text, assistant_text):
        """Store ONLY the redacted user message so raw PII never enters memory."""
        session = self.get_session(session_id)
        session["history"].append({"role": "user", "content": redacted_user_text})
        session["history"].append({"role": "assistant", "content": assistant_text})

    # ------------------------------------------------------------------
    # Innovation 1: Privacy-Aware PII Redaction
    # ------------------------------------------------------------------
    def redact_pii(self, text):
        """Mask USN, emails, Aadhaar-like numbers, and Indian mobile numbers before any API call."""
        redactions = []
        redacted = text

        def _mask_email(match):
            val = match.group(0)
            if val.lower() in PUBLIC_EMAILS:
                return val
            redactions.append({"type": "Email", "placeholder": "[REDACTED_EMAIL]"})
            return "[REDACTED_EMAIL]"

        def _mask_usn(match):
            redactions.append({"type": "USN", "placeholder": "[REDACTED_USN]"})
            return "[REDACTED_USN]"

        def _mask_aadhaar(match):
            redactions.append({"type": "Aadhaar/ID", "placeholder": "[REDACTED_ID]"})
            return "[REDACTED_ID]"

        def _mask_phone(match):
            redactions.append({"type": "Phone", "placeholder": "[REDACTED_PHONE]"})
            return "[REDACTED_PHONE]"

        # Order matters: emails -> USN -> 12-digit ID -> 10-digit mobile
        redacted = re.sub(
            r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
            _mask_email,
            redacted,
        )
        redacted = re.sub(
            r"\b[1-4][A-Za-z]{2}\d{2}[A-Za-z]{2,3}\d{3}\b",
            _mask_usn,
            redacted,
        )
        redacted = re.sub(
            r"(?<!\d)\d{4}[\s-]?\d{4}[\s-]?\d{4}(?!\d)",
            _mask_aadhaar,
            redacted,
        )
        redacted = re.sub(
            r"(?<!\d)(?:\+91[\s-]?)?[6-9]\d{4}[\s-]?\d{5}(?!\d)",
            _mask_phone,
            redacted,
        )
        return redacted, redactions

    # ------------------------------------------------------------------
    # Innovation 2: Context-Aware Memory Extraction & Compaction
    # ------------------------------------------------------------------
    def update_memory_from_text(self, text, session):
        """Extract structured student facts into a compact profile dict."""
        t = text.lower()
        profile = session["profile"]
        done = set(profile.get("done_steps", []))

        # Detect attendance % vs admission aggregate %
        pct_matches = re.findall(r"\b(\d{1,3}(?:\.\d+)?)\s*%", t)
        is_admission_ctx = any(w in t for w in ("admission", "puc", "12th", "aggregate", "board"))
        is_attendance_ctx = any(w in t for w in ("attendance", "shortage", "condonation", "nsar", "dx"))

        if pct_matches:
            val = float(pct_matches[0])
            if 0 <= val <= 100:
                if is_admission_ctx and not is_attendance_ctx:
                    profile["aggregate_pct"] = int(val) if val.is_integer() else val
                elif is_attendance_ctx or not is_admission_ctx:
                    profile["attendance_pct"] = int(val) if val.is_integer() else val
        else:
            att_plain = re.search(r"attendance\s*(?:is|of|:|=|around|about)?\s*(\d{1,3})\b", t)
            if att_plain and 0 <= int(att_plain.group(1)) <= 100:
                profile["attendance_pct"] = int(att_plain.group(1))

        # Attendance / condonation facts
        if "medical certificate" in t or ("medical" in t and "certificate" in t):
            profile["medical_cert"] = True
            done.add("has_certificate")
        if ("nss" in t or "ncc" in t) and "certificate" in t:
            profile["nss_ncc_cert"] = True
            done.add("has_certificate")
        if ("sports" in t or "cultural" in t) and "certificate" in t:
            profile["sports_cultural_cert"] = True
            done.add("has_certificate")
        if any(p in t for p in ("submitted before", "before semester end", "applied before")):
            profile["submitted_before_sem_end"] = True
        if any(p in t for p in ("principal recommended", "principal approved", "signed by principal")):
            profile["principal_recommended"] = True
        if any(p in t for p in ("passed cie", "cie passed", "cleared cie", "good cie", "cie ok")):
            profile["cie_passed"] = True
        if any(p in t for p in ("lab ok", "lab attendance ok", "passed lab", "cleared lab", "lab is above", "lab is ok")):
            profile["lab_attendance_ok"] = True

        # Admission facts
        if any(p in t for p in ("passed puc", "passed 12th", "cleared puc", "cleared 12th", "in puc", "in 12th")):
            profile["passed_puc"] = True
        if "physics" in t:
            profile["studied_physics"] = True
        if "math" in t:
            profile["studied_math"] = True
        if any(p in t for p in ("chemistry", "computer science", "cs", "biology", "electronics", "bio-technology", "biotech")):
            if is_admission_ctx or profile.get("passed_puc"):
                profile["studied_optional_science"] = True
        if any(p in t for p in ("sc ", "st ", "obc", "reserved category", "sc/st")):
            profile["reserved_category"] = True
        for exam in ("kcet", "comedk", "jee", "cet"):
            if exam in t and is_admission_ctx:
                profile["entrance_exam"] = exam

        # Already-completed workflow steps
        if any(p in t for p in ("checked results", "checked my results", "already checked result", "saw my result")):
            done.add("results_checked")
        if any(p in t for p in ("applied on portal", "applied on the portal", "submitted on portal", "created portal")):
            done.add("portal_application_created")
            done.add("results_checked")
        if any(p in t for p in ("paid fee", "paid the fee", "already paid")):
            done.add("fee_paid")
        if any(p in t for p in ("got attendance report", "have attendance report", "attendance statement")):
            done.add("has_attendance_report")
        if any(p in t for p in ("submitted condonation", "submitted the condonation")):
            done.add("form_submitted")

        profile["done_steps"] = sorted(done)

    def compact_memory(self, session):
        """
        Keep only the most recent MAX_RECENT_TURNS verbatim + compact structured profile dict.
        Measures exact character/token savings compared with sending the full history.
        """
        history = session["history"]
        recent = history[-MAX_RECENT_TURNS:]

        compact_profile = {
            k: v for k, v in session["profile"].items()
            if v not in (None, False, [], "")
        }
        raw_chars = sum(len(m["content"]) for m in history)
        sent_chars = sum(len(m["content"]) for m in recent) + len(json.dumps(compact_profile))

        if raw_chars > 0:
            saved_pct = round(max(0.0, (1.0 - sent_chars / raw_chars) * 100.0), 1)
        else:
            saved_pct = 0.0

        return recent, compact_profile, {
            "raw_turns": len(history),
            "sent_turns": len(recent),
            "raw_chars": raw_chars,
            "compacted_chars": sent_chars,
            "est_tokens_saved": max(0, (raw_chars - sent_chars) // 4),
            "saved_pct": saved_pct,
        }

    # ------------------------------------------------------------------
    # Intent Detection
    # ------------------------------------------------------------------
    def detect_intent(self, text, session):
        t = text.lower().strip()
        profile = session["profile"]

        # Greetings (short casual openers with no academic keywords)
        greeting_words = {"hi", "hello", "hey", "good morning", "good afternoon", "good evening", "thanks", "thank you"}
        clean_t = re.sub(r"[^a-z\s]", "", t).strip()
        if clean_t in greeting_words or (len(t.split()) <= 3 and clean_t.startswith(("hi ", "hello ", "hey "))):
            return "greeting"

        # Multi-step planning intent (CO5 Part B)
        planning_cues = (
            "steps", "step by step", "step-by-step", "procedure", "process",
            "checklist", "how do i apply", "how to apply", "next step",
            "what should i do", "remaining steps", "guide me through",
        )
        if any(cue in t for cue in planning_cues):
            if any(w in t for w in ("condonation", "revaluation", "reevaluation", "photocopy", "admission")) or profile.get("last_workflow") or profile.get("attendance_pct") is not None:
                return "planning"

        # FOL Reasoning intent (CO4 + CO5 Part A)
        sample_names = ("rahul", "ananya", "kiran", "arjun")
        reasoning_cues = (
            "eligible", "eligibility", "qualify", "must repeat", "nsar", "dx grade",
            "can i write", "can i appear", "who is eligible", "prove", "shortage",
        )
        has_personal_stats = (
            any(w in t for w in ("my attendance", "i have ", "i got ", "my aggregate"))
            and any(w in t for w in ("%", "medical", "certificate", "exam", "see", "admission", "eligible", "condonation"))
        )
        if any(name in t for name in sample_names) and any(w in t for w in ("eligible", "repeat", "exam", "see", "admission", "status", "why", "check")):
            return "fol_reasoning"
        if "who" in t and ("eligible" in t or "see" in t):
            return "fol_reasoning"
        if has_personal_stats or (any(c in t for c in reasoning_cues) and ("am i" in t or "my " in t or "i " in t or "can i" in t)):
            return "fol_reasoning"

        # General KB Search (CO2/CO3)
        return "search"

    # ------------------------------------------------------------------
    # CO2 & CO3 Search Comparison
    # ------------------------------------------------------------------
    def run_search(self, text):
        # Strip redacted PII fields like "my USN is [REDACTED_USN]" or "phone [REDACTED_PHONE]"
        cleaned = re.sub(
            r"\b(?:my\s+)?(?:usn|phone|mobile|cell|number|no\.?|email|e-mail|aadhaar|id)\s*(?:is|:|=)?\s*\[REDACTED_[A-Z_]+\]",
            " ",
            text,
            flags=re.IGNORECASE,
        )
        cleaned = re.sub(r"\[REDACTED_[A-Z_]+\]", " ", cleaned)
        cleaned = cleaned.strip() or text

        r_bfs = bfs_search(self.kb, cleaned)
        r_dfs = dfs_search(self.kb, cleaned)
        r_ast = astar_search(self.kb, cleaned)
        return {"bfs": r_bfs, "dfs": r_dfs, "astar": r_ast}

    # ------------------------------------------------------------------
    # CO4 & CO5 Backward Chaining Reasoning
    # ------------------------------------------------------------------
    def run_reasoning(self, text, session):
        t = text.lower()
        profile = session["profile"]

        # Case 1: Named sample student from co4_fol.py
        for student in ("rahul", "ananya", "kiran"):
            if student in t:
                see_res = backward_chain(self.base_fol, f"eligible_for_see({student}, cs501)")
                extra = []
                primary = see_res
                if not see_res["proved"]:
                    rep_res = backward_chain(self.base_fol, f"must_repeat_course({student}, cs501)")
                    extra.append({
                        "goal": rep_res["query"],
                        "proved": rep_res["proved"],
                        "proof_lines": format_proof(rep_res["solutions"][0]["proof"]) if rep_res["proved"] else [],
                    })
                    if "repeat" in t or "nsar" in t or "dx" in t:
                        primary = rep_res
                if primary["proved"]:
                    summary = f"PROVED: {primary['query']} is TRUE based on GCEM FOL rules."
                    proof_lines = format_proof(primary["solutions"][0]["proof"])
                    bindings = [s["bindings"] for s in primary["solutions"] if s["bindings"]]
                else:
                    summary = f"NOT PROVED: {primary['query']} could not be proved."
                    if extra and extra[0]["proved"]:
                        summary += f" However, {extra[0]['goal']} is PROVED (below 75% attendance -> DX/NSAR)."
                    proof_lines = []
                    bindings = []
                return {
                    "goal": primary["query"],
                    "proved": primary["proved"],
                    "summary": summary,
                    "bindings": bindings,
                    "proof_lines": proof_lines,
                    "missing": [],
                    "dynamic_facts": [],
                    "extra_queries": extra,
                }

        # Case 2: Sample admission applicant
        if "arjun" in t:
            res = backward_chain(self.base_fol, "eligible_for_admission(arjun)")
            proof_lines = format_proof(res["solutions"][0]["proof"]) if res["proved"] else []
            return {
                "goal": res["query"],
                "proved": res["proved"],
                "summary": "PROVED: Arjun qualifies for B.E. admission under Karnataka reserved-category rules (R12 & R10)."
                if res["proved"] else "NOT PROVED: Arjun does not satisfy the admission rules.",
                "bindings": [],
                "proof_lines": proof_lines,
                "missing": [],
                "dynamic_facts": [],
                "extra_queries": [],
            }

        # Case 3: Open variable query ("Who is eligible for SEE?")
        if "who" in t and ("eligible" in t or "see" in t):
            res = backward_chain(self.base_fol, "eligible_for_see(S, cs501)")
            bindings = [s["bindings"] for s in res["solutions"]]
            names = ", ".join(b["S"].capitalize() for b in bindings if "S" in b)
            proof_lines = []
            for idx, sol in enumerate(res["solutions"], start=1):
                proof_lines.append(f"--- Solution {idx}: {sol['bindings']} ---")
                proof_lines.extend(format_proof(sol["proof"], indent=1))
            return {
                "goal": res["query"],
                "proved": res["proved"],
                "summary": f"PROVED ({len(bindings)} solution(s)): {names} satisfy SEE eligibility for cs501."
                if res["proved"] else "NOT PROVED: No matching students found.",
                "bindings": bindings,
                "proof_lines": proof_lines,
                "missing": [],
                "dynamic_facts": [],
                "extra_queries": [],
            }

        # Case 4: Dynamic reasoning from live user facts + session memory
        temp_fol = self.base_fol.clone()
        dynamic_facts = []

        def _add(fact_str):
            temp_fol.add_fact(fact_str)
            dynamic_facts.append(fact_str)

        is_admission = any(w in t for w in ("admission", "puc", "12th", "aggregate", "kcet", "comedk")) and "attendance" not in t

        if is_admission:
            _add("applicant(you)")
            missing = []
            if profile.get("passed_puc"):
                _add("passed_puc(you)")
            else:
                missing.append("2nd PUC / 12th pass confirmation")
            if profile.get("studied_physics"):
                _add("studied(you, physics)")
            else:
                missing.append("Physics studied in 2nd PUC/12th")
            if profile.get("studied_math"):
                _add("studied(you, mathematics)")
            else:
                missing.append("Mathematics studied in 2nd PUC/12th")
            if profile.get("studied_optional_science"):
                _add("studied_optional_science(you)")
            else:
                missing.append("Approved optional subject (Chemistry/CS/Bio/Electronics/Biotech)")

            agg = profile.get("aggregate_pct")
            if profile.get("reserved_category"):
                _add("reserved_category(you)")
            if agg is not None:
                if agg >= 45:
                    _add("aggregate_ge_45(you)")
                    _add("aggregate_ge_40(you)")
                elif agg >= 40:
                    _add("aggregate_ge_40(you)")
                else:
                    missing.append(f"Aggregate marks ({agg}%) are below the 40% minimum threshold")
            else:
                missing.append("PUC/12th aggregate percentage")

            exam = profile.get("entrance_exam")
            if exam:
                _add(f"qualified_entrance(you, {exam})")
            else:
                missing.append("Entrance exam qualification (CET/COMEDK/JEE)")

            res = backward_chain(temp_fol, "eligible_for_admission(you)")
            proof_lines = format_proof(res["solutions"][0]["proof"]) if res["proved"] else []
            profile["last_workflow"] = "admission"
            return {
                "goal": res["query"],
                "proved": res["proved"],
                "summary": "PROVED: Based on the details you shared, you satisfy the B.E. admission eligibility rules."
                if res["proved"] else "NOT YET PROVED: More eligibility details are missing or below the threshold.",
                "bindings": [],
                "proof_lines": proof_lines,
                "missing": [] if res["proved"] else missing,
                "dynamic_facts": dynamic_facts,
                "extra_queries": [],
            }

        # Default dynamic case: Attendance / SEE Eligibility
        _add("student(you)")
        _add("enrolled(you, course)")
        missing = []
        att = profile.get("attendance_pct")

        if att is not None:
            if att >= 85:
                _add("attendance_ge_85(you, course)")
            elif att >= 75:
                _add("attendance_75_to_84(you, course)")
                profile["last_workflow"] = "condonation"
            else:
                _add("attendance_below_75(you, course)")
        else:
            missing.append("Your exact attendance percentage in the course")

        if profile.get("medical_cert"):
            _add("has_valid_ground(you, medical)")
            _add("has_document(you, medical_certificate)")
        if profile.get("nss_ncc_cert"):
            _add("has_valid_ground(you, nss_ncc)")
            _add("has_document(you, activity_certificate)")
        if profile.get("sports_cultural_cert"):
            _add("has_valid_ground(you, sports_cultural)")
            _add("has_document(you, activity_certificate)")
        if profile.get("submitted_before_sem_end"):
            _add("submitted_before_sem_end(you, course)")
        if profile.get("principal_recommended"):
            _add("principal_recommended(you, course)")
        if profile.get("lab_attendance_ok"):
            _add("lab_attendance_ok(you, course)")
        if profile.get("cie_passed"):
            _add("cie_passed(you, course)")

        # If severely short (< 75%), test DX/NSAR rule directly
        extra = []
        if att is not None and att < 75:
            rep_res = backward_chain(temp_fol, "must_repeat_course(you, course)")
            see_res = backward_chain(temp_fol, "eligible_for_see(you, course)")
            proof_lines = format_proof(rep_res["solutions"][0]["proof"]) if rep_res["proved"] else []
            return {
                "goal": see_res["query"],
                "proved": False,
                "summary": f"NOT ELIGIBLE (DX/NSAR): Attendance {att}% is below 75%, exceeding the 10% condonation limit. Rule R8/R9 proves must_repeat_course(you, course).",
                "bindings": [],
                "proof_lines": proof_lines,
                "missing": [],
                "dynamic_facts": dynamic_facts,
                "extra_queries": [{
                    "goal": rep_res["query"],
                    "proved": rep_res["proved"],
                    "proof_lines": proof_lines,
                }],
            }

        # Check SEE eligibility and list any missing prerequisites clearly
        see_res = backward_chain(temp_fol, "eligible_for_see(you, course)")
        if see_res["proved"]:
            return {
                "goal": see_res["query"],
                "proved": True,
                "summary": "PROVED: Based on the details you provided, you meet the SEE eligibility rules (verify with your department).",
                "bindings": [],
                "proof_lines": format_proof(see_res["solutions"][0]["proof"]),
                "missing": [],
                "dynamic_facts": dynamic_facts,
                "extra_queries": [],
            }

        if att is not None and 75 <= att < 85:
            if not (profile.get("medical_cert") or profile.get("nss_ncc_cert") or profile.get("sports_cultural_cert")):
                missing.append("Valid supporting certificate (medical, NSS/NCC, sports, or cultural)")
            if not profile.get("submitted_before_sem_end"):
                missing.append("Submission of condonation application before semester end")
            if not profile.get("principal_recommended"):
                missing.append("Principal's recommendation (approval is not automatic)")
        if not profile.get("lab_attendance_ok"):
            missing.append("Separate lab/practical attendance confirmation")
        if not profile.get("cie_passed"):
            missing.append("CIE internal assessment requirement confirmation")

        summary = "NOT YET PROVED: "
        if att is not None and 75 <= att < 85:
            summary += f"With {att}% attendance you fall in the 75% to below 85% condonation band, but SEE eligibility needs additional confirmed facts."
        else:
            summary += "More student facts are needed to prove SEE eligibility."

        return {
            "goal": see_res["query"],
            "proved": False,
            "summary": summary,
            "bindings": [],
            "proof_lines": [],
            "missing": missing,
            "dynamic_facts": dynamic_facts,
            "extra_queries": extra,
        }

    # ------------------------------------------------------------------
    # CO5 Part B: Multi-Step Planning
    # ------------------------------------------------------------------
    def run_planning(self, text, session):
        t = text.lower()
        profile = session["profile"]

        if any(w in t for w in ("revaluation", "reevaluation", "photocopy", "rechecking")):
            wf = "revaluation"
        elif any(w in t for w in ("admission", "apply for be", "b.e.", "enroll")):
            wf = "admission"
        elif any(w in t for w in ("condonation", "shortage", "attendance", "medical")):
            wf = "condonation"
        elif profile.get("last_workflow"):
            wf = profile["last_workflow"]
        else:
            return None

        profile["last_workflow"] = wf
        init_state = set(profile.get("done_steps", []))
        return plan_workflow(wf, initial_state=init_state, kb=self.kb)

    # ------------------------------------------------------------------
    # Full Turn Orchestration
    # ------------------------------------------------------------------
    def process(self, user_message, session_id):
        session = self.get_session(session_id)

        # 1. Privacy redaction FIRST
        redacted_query, redactions = self.redact_pii(user_message.strip())

        # 2. Extract facts into compact session memory
        self.update_memory_from_text(redacted_query, session)

        # 3. Intent classification
        intent = self.detect_intent(redacted_query, session)

        # 4. Run CO2/CO3 search comparison on every non-greeting query
        search = self.run_search(redacted_query) if intent != "greeting" else None
        if search and search["astar"]["node_id"]:
            session["profile"]["last_topic"] = search["astar"]["node_id"]

        # 5. Run CO4/CO5 reasoning or CO5 planning when appropriate
        reasoning = None
        planning = None
        if intent == "fol_reasoning":
            reasoning = self.run_reasoning(redacted_query, session)
        elif intent == "planning":
            planning = self.run_planning(redacted_query, session)
            if planning is None:
                intent = "search"

        # 6. Memory compaction stats
        recent_history, compact_profile, compaction = self.compact_memory(session)

        # 7. Assemble grounded context string for LLM + verifier + offline fallback
        context_parts = []
        kb_ref_parts = []
        fallback_parts = []

        if search and search["astar"]["found"]:
         node = search["astar"]
         node_id = node["node_id"]
         node_obj = self.kb["nodes"][node_id]
         context_parts.append(
             f"KB Node ({node_id} - {node['title']}): {node['summary']}"
         )
         kb_ref_parts.append(node["summary"])
         if intent == "search":
             fallback_parts.append(f"**{node['title']}**\n{node['summary']}")

         # If search stopped on a hub node (has children), also include the best matching child
         query_toks = set(node.get("query_tokens", []))
         parent_hits = count_matches(node_obj, query_toks)
         best_child = None
         best_hits = 0
         for child_id in node_obj.get("neighbors", []):
             child_obj = self.kb["nodes"].get(child_id)
             if not child_obj:
                 continue
             hits = count_matches(child_obj, query_toks)
             if hits >= parent_hits and hits > best_hits:
                 best_hits = hits
                 best_child = (child_id, child_obj)
         if best_child:
             cid, cobj = best_child
             context_parts.append(
                 f"KB Child Node ({cid} - {cobj['title']}): {cobj['summary']}"
             )
             kb_ref_parts.append(cobj["summary"])
             if intent == "search":
                 fallback_parts.append(f"**{cobj['title']}**\n{cobj['summary']}")
        elif intent == "greeting":
            fallback_parts.append(
                "Hello! I am the GCEM AI Academic Assistant. Ask me about admissions, "
                "attendance rules, condonation, exams, revaluation, eligibility checks, or step-by-step processes."
            )

        if reasoning:
            context_parts.append(f"FOL Reasoning Verdict ({reasoning['goal']}): {reasoning['summary']}")
            kb_ref_parts.append(reasoning["summary"])
            if reasoning["proof_lines"]:
                context_parts.append("Proof Tree:\n" + "\n".join(reasoning["proof_lines"]))
            if reasoning["missing"]:
                miss_txt = "Missing facts required to confirm: " + "; ".join(reasoning["missing"])
                context_parts.append(miss_txt)
                kb_ref_parts.append(miss_txt)
            fb = f"**Logical Reasoning Result (`{reasoning['goal']}`)**\n{reasoning['summary']}"
            if reasoning["missing"]:
                fb += "\n\n**Still needed to confirm:**\n" + "\n".join(f"- {m}" for m in reasoning["missing"])
            fallback_parts.append(fb)

        if planning and planning.get("found"):
            steps_txt = "\n".join(f"{s['step']}. {s['description']}" for s in planning["steps"])
            skipped_txt = ", ".join(planning["initial_state"]) if planning["initial_state"] else "none"
            context_parts.append(
                f"Multi-Step Plan ({planning['title']}, already done: {skipped_txt}):\n{steps_txt}"
            )
            kb_ref_parts.append(steps_txt)
            if planning.get("kb_reference"):
                kb_ref_parts.append(planning["kb_reference"])
            fallback_parts.append(f"**{planning['title']}**\n{steps_txt}")

        if not fallback_parts:
            fallback_parts.append(
                "I could not find an exact match in the GCEM knowledge base. "
                "Try asking about attendance, condonation, SEE exams, revaluation, admission eligibility, branches, hostel, or campus rules."
            )

        return {
            "session_id": session_id,
            "intent": intent,
            "redacted_query": redacted_query,
            "redactions": redactions,
            "memory_profile": compact_profile,
            "compaction": compaction,
            "recent_history": recent_history,
            "search": search,
            "reasoning": reasoning,
            "planning": planning,
            "grounded_context": "\n\n".join(context_parts) if context_parts else "No specific KB node matched.",
            "kb_reference_text": " ".join(kb_ref_parts),
            "fallback_reply": "\n\n".join(fallback_parts),
        }