# TicketPilot - Support Ticket Triage Agent (Gemini API Tool Calling)

An AI engineering project built with the `google-genai` SDK (`gemini-2.5-flash`) that demonstrates how Large Language Models use **function calling (tool use)** to retrieve real-time data from Python functions instead of guessing, evolving from a single-turn tool-calling script (Week 1) into a multi-turn **Support Ticket Triage Agent** (Week 2).

## What is a Tool Call?

LLMs cannot directly run code or access private databases on their own. **Tool calling** is a 4-step relay between the model and your application:

1. **Tool Definition:** You pass a Python function (with type hints and a clear docstring) to the model so it knows what tools exist and what arguments they expect.
2. **Tool Request:** When a user asks a question that requires external data (e.g., *"What's the status of order A123?"*), the model replies with a structured `FunctionCall` request instead of plain text.
3. **Local Execution (Glue Code):** Your Python script reads the requested function name and arguments, runs the actual Python function locally, and captures the dictionary output.
4. **Final Grounded Answer:** Your script sends the function's output back to the model, which uses those real facts to write a natural-language answer.

## Week 2 Upgrade: Multi-Round Triage Agent

In Week 2, the single-prompt script was upgraded into **TicketPilot**, a batch support-ticket triage agent with automatic function calling disabled (`disable=True`) so the Python glue loop stays in full control across multiple tool rounds.

### Toolset
- `classify_ticket_category(text: str)` - Classifies ticket text into `billing`, `shipping`, `bug`, or `other` using keyword matching.
- `lookup_order_status(order_id: str)` - Retrieves order status, ETA, delivery window metadata, and refundability from `ORDERS_DB`.
- `lookup_customer(email: str)` - Looks up customer profile details and `latest_order_id` from `CUSTOMERS_DB` when an order ID is missing.
- `check_refund_eligibility(order_id: str)` - Evaluates whether an order is eligible for a standard refund based on order status and the 30-day delivery window.
- `escalate_to_human(reason: str, ticket_id: str = "UNKNOWN")` - Flags high-risk, ambiguous, or policy-exception tickets for human review and tracks escalation count across the batch.

### Multi-Round Tool-Calling Loop & Safeguards
- **Manual Glue Loop:** Inspects `FunctionCall` parts on each turn, executes the matching Python function from `TOOL_REGISTRY`, and appends structured `FunctionResponse` parts back into `contents` until the model returns a final reply.
- **Safety Cap (`max_rounds`):** Caps tool-calling iterations per ticket (default `5`), logging a warning and returning a fallback notice if the cap is reached.
- **Retry & Pacing:** Includes automatic retry handling and request pacing for transient rate-limit (`429`) and server (`503`) responses during batch runs.

### Prompt & Tool Refinement Highlights
- **Preventing Unnecessary Customer Lookups:** Tightened `SYSTEM_PROMPT` so `lookup_customer` is only invoked for order, shipping, or refund tickets missing an `order_id`, avoiding unnecessary lookups on pure bug reports (`T-107`-`T-109`).
- **Argument Resilience:** Made `ticket_id` optional in `escalate_to_human` and guarded tool execution with `try/except TypeError` after catching a missing-argument call during batch testing.

## Project Structure

- `main.py` - Defines the triage `SYSTEM_PROMPT`, the 5 support tools, `TOOL_REGISTRY`, rate-limit retry logic, and the multi-round `triage_ticket` loop with a `max_rounds` safety cap.
- `tickets.json` - 12 sample support tickets covering shipping lookups, missing order IDs, eligible/ineligible refunds, bug reports, corporate inquiries, and high-risk escalations.
- `.gitignore` - Excludes `.env` and `venv/` so secret API keys are never committed to Git.
- `.env` *(local only)* - Stores `GEMINI_API_KEY`.

## How to Run

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/TeeShema/TicketPilot-Support-Ticket-Triage-Agent.git](https://github.com/TeeShema/TicketPilot-Support-Ticket-Triage-Agent.git)
   cd TicketPilot-Support-Ticket-Triage-Agent
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install google-genai python-dotenv
   ```

4. **Configure your API key:**
   Create a `.env` file in the project root and add your free key from Google AI Studio:
   ```env
   GEMINI_API_KEY=your_api_key_here
   ```

5. **Run the batch triage agent:**
   ```bash
   python main.py
   ```

   ## Week 3: Policy-Grounded Replies (RAG)

To prevent the agent from guessing refund, shipping, or warranty rules, TicketPilot now includes a lightweight Retrieval-Augmented Generation (RAG) module exposed as a callable tool.

### What Was Added
- **`policies/`** - Four short `.txt` policy documents containing concrete company rules:
  - `refund_policy.txt`
  - `shipping_policy.txt`
  - `escalation_policy.txt`
  - `warranty_policy.txt`
- **`rag.py`** - Handles text chunking (`chunk_text`), embedding via `gemini-embedding-001`, SHA-256 hash-keyed JSON caching (`policy_cache.json`, gitignored so unchanged chunks are not re-embedded), and cosine similarity search (`search_policy_docs(query, top_k=3)`).
- **`main.py`** - Registers `search_policy_docs` alongside the Week 2 tools in `TOOL_REGISTRY` and updates `SYSTEM_PROMPT` to:
  1. Call `search_policy_docs` before drafting any reply mentioning refunds, deadlines, shipping windows, warranties, or policy rules.
  2. Cite the retrieved `chunk_id`(s) under `Policy Citations:`.
  3. Explicitly respond **"cannot confirm"** instead of inventing rules when a policy is not covered by the documents.

### How Retrieval Fits Into the Tool-Calling Loop
Rather than forcing retrieval as a fixed pre-step on every ticket, `search_policy_docs` works as a standard callable tool. For bug reports (e.g., `T-107`) or simple order-status lookups (`T-101`), the model skips retrieval. For policy-related tickets (`T-104`, `T-105`, `T-106`, `T-111`), the model invokes `search_policy_docs` mid-loop, reads the top-3 ranked chunks, and cites the relevant `chunk_id` in its final reply.