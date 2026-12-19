import os
import uuid
from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request
from openai import OpenAI

from co1_agent import AcademicAgent
from verifier import verify_response

load_dotenv()

API_KEY = os.getenv("AI_API_KEY", "").strip()
BASE_URL = os.getenv("AI_BASE_URL", "https://api.groq.com/openai/v1").strip()
MODEL_NAME = os.getenv("AI_MODEL", "openai/gpt-oss-20b").strip()

app = Flask(__name__)
agent = AcademicAgent("knowledge_base.json")

client = None
if API_KEY and "paste-your-real-key" not in API_KEY:
    client = OpenAI(api_key=API_KEY, base_url=BASE_URL, timeout=20.0, max_retries=1)

SYSTEM_PROMPT = """You are the GCEM AI Academic Assistant for Gopalan College of Engineering and Management (Autonomous), Whitefield, Bengaluru.

Strict grounding rules:
1. Answer ONLY using the provided Grounded Context (knowledge base summary, FOL reasoning verdict, proof tree, and multi-step plan).
2. Do NOT invent percentages, rupee fees, deadlines, dates, phone numbers, or policies that are not in the Grounded Context.
3. If the context mentions [Verify], remind the student to confirm the exact detail with the relevant GCEM office or Exam Cell.
4. Never contradict the FOL Reasoning Verdict (e.g., if marked NOT PROVED or DX/NSAR, clearly explain why and list any missing confirmations).
5. Preserve placeholders such as [REDACTED_USN], [REDACTED_PHONE], [REDACTED_EMAIL], or [REDACTED_ID] exactly as written—do not ask the student to share private details again.
6. If a multi-step plan is given, present the steps clearly as a numbered list.
7. Keep your tone warm, clear, concise, and helpful for college students.
8. Never invent alternative thresholds (such as claiming lab attendance is "often 75%"), masked phone placeholders (+91-80-xxxx-xxxx), guest houses, or imaginary portal sections ("Hostel Booking") not stated in Grounded Context. If the Grounded Context does not contain a requested fact, say so directly and tell the student to verify with the GCEM office.
"""


def _compact_search_trace(search_result):
    """Trim verbose fields so the browser AI Trace panel stays crisp."""
    if not search_result:
        return None
    out = {}
    for key in ("bfs", "dfs", "astar"):
        item = search_result[key]
        out[key] = {
            "algorithm": item["algorithm"],
            "node_id": item["node_id"],
            "title": item["title"],
            "match_type": item["match_type"],
            "nodes_explored": item["nodes_explored"],
            "path": item["path"],
        }
        if key == "astar":
            out[key]["trace"] = item.get("trace", [])
            out[key]["final_cost_f"] = item.get("final_cost_f")
    return out


def _generate_reply(turn):
    """Call GroqCloud (via OpenAI SDK) with compacted memory; fall back cleanly on errors."""
    if client is None:
        return turn["fallback_reply"], "fallback", "API key not configured in .env; served verified offline answer."

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    # Include compact profile dictionary if non-empty
    if turn["memory_profile"]:
        messages.append({
            "role": "system",
            "content": f"Active Student Memory Profile: {turn['memory_profile']}",
        })

    # Include only the compacted recent conversation history
    messages.extend(turn["recent_history"])

    # Attach grounded KB / FOL / Plan context for the current turn
    messages.append({
        "role": "system",
        "content": f"Grounded Context for this query:\n{turn['grounded_context']}",
    })
    messages.append({"role": "user", "content": turn["redacted_query"]})

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            temperature=0.2,
            max_tokens=500,
        )
        content = (response.choices[0].message.content or "").strip()
        if not content:
            return turn["fallback_reply"], "fallback", "Empty API reply; served verified offline answer."
        return content, "groq", None
    except Exception as exc:
        short_err = str(exc).split("\n")[0][:120]
        return (
            turn["fallback_reply"],
            "fallback",
            f"API unavailable ({short_err}); served verified offline answer.",
        )


@app.route("/")
def index():
    return render_template("index.html", model_name=MODEL_NAME)


@app.route("/api/health")
def health():
    return jsonify({
        "status": "ok",
        "model": MODEL_NAME,
        "api_configured": client is not None,
    })


@app.route("/api/reset", methods=["POST"])
def reset():
    data = request.get_json(silent=True) or {}
    session_id = str(data.get("session_id", "")).strip()
    if session_id:
        agent.reset_session(session_id)
    return jsonify({"status": "reset"})


@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    user_message = str(data.get("message", "")).strip()
    session_id = str(data.get("session_id", "")).strip() or str(uuid.uuid4())

    if not user_message:
        return jsonify({"error": "Please enter a message before sending."}), 400
    if len(user_message) > 1000:
        return jsonify({"error": "Please keep your message under 1000 characters."}), 400

    # Run CO1 -> CO2/CO3 -> CO4/CO5 pipeline
    turn = agent.process(user_message, session_id)

    # Call GroqCloud (or graceful deterministic fallback)
    reply_text, api_status, api_note = _generate_reply(turn)

    # Innovation 3: Verify reply against grounded KB / FOL / Plan facts
    if turn["intent"] == "greeting" and api_status == "groq":
        verification = {
            "score": 100,
            "status": "VERIFIED",
            "grounding_overlap_pct": 100.0,
            "checks_passed": ["Greeting message—no academic policy claims to cross-check."],
            "flags": [],
            "fallback_mode": False,
        }
    else:
        verification = verify_response(
            reply_text=reply_text,
            kb_text=turn["kb_reference_text"],
            user_text=turn["redacted_query"],
            memory_profile=turn["memory_profile"],
            reasoning=turn["reasoning"],
            planning=turn["planning"],
            fallback_mode=(api_status == "fallback"),
        )

    # Save redacted turn into conversation memory
    agent.record_turn(session_id, turn["redacted_query"], reply_text)

    return jsonify({
        "reply": reply_text,
        "session_id": session_id,
        "model": MODEL_NAME,
        "api_status": api_status,
        "api_note": api_note,
        "verification": verification,
        "trace": {
            "intent": turn["intent"],
            "redacted_query": turn["redacted_query"],
            "redactions": turn["redactions"],
            "memory_profile": turn["memory_profile"],
            "compaction": turn["compaction"],
            "search": _compact_search_trace(turn["search"]),
            "reasoning": turn["reasoning"],
            "planning": turn["planning"],
        },
    })


if __name__ == "__main__":
    print(f"Starting GCEM AI Academic Assistant on http://127.0.0.1:5000 (model: {MODEL_NAME})")
    app.run(host="127.0.0.1", port=5000, debug=True)