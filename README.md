# GCEM AI Academic Assistant (BCS515B)

An integrated AI-powered College Information & Academic Assistance chatbot built with **Flask**, **HTML/CSS/JavaScript**, and the **OpenAI Python SDK** (configured for free-tier **GroqCloud** using `openai/gpt-oss-20b`, switchable to OpenAI GPT via `.env`).

## Features & CO Mapping
- **CO1 (`co1_agent.py`):** Intelligent agent with intent routing, session context, PII redaction, and memory compaction
- **CO2 (`co2_search.py`):** BFS and DFS search over the shared `knowledge_base.json` graph
- **CO3 (`co3_astar.py`):** A* heuristic search (`f(n) = g(n) + h(n)`)
- **CO4 (`co4_fol.py`):** First-Order Logic predicates, facts, Horn-clause rules, and Robinson's unification
- **CO5 (`co5_reason_plan.py`):** Backward-chaining proof trees and STRIPS-style BFS multi-step planning
- **Innovative Features:**
  1. Privacy-aware PII redaction before external API calls
  2. Context-aware memory compaction (last 4 messages + active structured facts)
  3. Confidence-based response verification and hallucination guard (`verifier.py`)

## Benchmark Highlights (`python evaluate.py`)
- A* explored **73.0% fewer nodes than BFS** (avg 3.4 vs. 12.5) and **69.3% fewer than DFS** (avg 11.0)
- Routing & logic test suite: **9/9 passed (100%)**
- PII redaction accuracy: **4/4 passed**
- Memory compaction: **55.9% smaller** by Turn 6 (~359 tokens saved)
- Verification guard (synthetic labeled drafts): **4/4 hallucinations caught, 0/2 false positives**

## Run Locally (Linux / macOS)
```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt