import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

from rag import search_policy_docs

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

ORDERS_DB = {
    "A123": {
        "order_id": "A123",
        "status": "Shipped",
        "eta": "Tomorrow",
        "days_since_delivery": None,
        "refundable": False,
    },
    "B456": {
        "order_id": "B456",
        "status": "Processing",
        "eta": "3-5 business days",
        "days_since_delivery": None,
        "refundable": True,
    },
    "C789": {
        "order_id": "C789",
        "status": "Delivered",
        "eta": "Delivered yesterday",
        "days_since_delivery": 1,
        "refundable": True,
    },
    "D321": {
        "order_id": "D321",
        "status": "Out for Delivery",
        "eta": "Today by 6:00 PM",
        "days_since_delivery": None,
        "refundable": False,
    },
    "E654": {
        "order_id": "E654",
        "status": "Delayed",
        "eta": "2 additional business days",
        "days_since_delivery": 60,
        "refundable": False,
    },
    "F987": {
        "order_id": "F987",
        "status": "Cancelled",
        "eta": "N/A",
        "days_since_delivery": None,
        "refundable": False,
    },
}

CUSTOMERS_DB = {
    "ada@example.com": {
        "name": "Adaeze Okafor",
        "email": "ada@example.com",
        "tier": "Pro",
        "latest_order_id": "A123",
    },
    "tunde@example.com": {
        "name": "Tunde Adeyemi",
        "email": "tunde@example.com",
        "tier": "Standard",
        "latest_order_id": "B456",
    },
    "chioma@example.com": {
        "name": "Chioma Nwosu",
        "email": "chioma@example.com",
        "tier": "Enterprise",
        "latest_order_id": "C789",
    },
    "kola@example.com": {
        "name": "Kola Balogun",
        "email": "kola@example.com",
        "tier": "Pro",
        "latest_order_id": "D321",
    },
    "zainab@example.com": {
        "name": "Zainab Musa",
        "email": "zainab@example.com",
        "tier": "Standard",
        "latest_order_id": "E654",
    },
}

ESCALATION_LOG: list[dict[str, str]] = []

SYSTEM_PROMPT = """You are TicketPilot, a customer support triage agent.
For each support ticket:
1. Call `classify_ticket_category` using the ticket's subject and body so a category is always determined.
2. Only if the ticket is about an order, shipping, or refund AND `order_id` is missing or null, call `lookup_customer` using `customer_email` to find `latest_order_id`. Do NOT call `lookup_customer` for bug reports or general inquiries.
3. When a ticket asks about shipping status, delivery ETA, or a specific order, call `lookup_order_status`.
4. When a ticket asks about a refund or billing adjustment on an order, always check both `lookup_order_status` and `check_refund_eligibility` before replying about a refund.
5. Before drafting any reply that mentions a refund, deadline, shipping window, warranty, or policy rule, call `search_policy_docs` first.
6. Call `escalate_to_human` if the customer threatens legal action or a bank chargeback, requests an exception to policy, or the ticket is too ambiguous or contradictory to resolve safely.
7. Keep your final response concise and structured with:
  - Suggested Category: <billing | shipping | bug | other>
  - Draft Reply: <short, polite, grounded response>
  - Policy Citations: <comma-separated chunk_id values from search_policy_docs, or none>
If a policy question is not covered by any retrieved policy chunk, explicitly say "cannot confirm" instead of inventing a rule.
Never guess order statuses, ETAs, or refund eligibility when a tool returns an error or missing record."""


def lookup_order_status(order_id: str) -> dict:
    """Look up the shipping status and estimated arrival for a given order ID.

    Args:
        order_id: The order identifier (for example, 'A123').

    Returns:
        A dictionary containing the order status details or an error message.
    """
    normalized_id = order_id.strip().upper()
    if normalized_id in ORDERS_DB:
        return ORDERS_DB[normalized_id]
    return {"error": f"Order '{order_id}' was not found."}


def lookup_customer(email: str) -> dict:
    """Look up a customer profile and their latest order ID by email address.

    Args:
        email: The customer's email address (for example, 'ada@example.com').

    Returns:
        A dictionary containing the customer profile or an error message.
    """
    normalized_email = email.strip().lower()
    if normalized_email in CUSTOMERS_DB:
        return CUSTOMERS_DB[normalized_email]
    return {"error": f"Customer with email '{email}' was not found."}


def classify_ticket_category(text: str) -> dict:
    """Classify support ticket text into billing, shipping, bug, or other using keyword rules.

    Args:
        text: Combined subject and body text of the support ticket.

    Returns:
        A dictionary containing the matched category.
    """
    lowered = text.lower()
    if any(
        kw in lowered
        for kw in ["refund", "charged", "chargeback", "invoice", "billing", "card", "duplicate"]
    ):
        category = "billing"
    elif any(
        kw in lowered
        for kw in ["shipping", "shipped", "delivery", "deliver", "track", "tracking", "package", "arrived", "eta"]
    ):
        category = "shipping"
    elif any(
        kw in lowered
        for kw in ["crash", "crashes", "error", "500", "bug", "broken", "freeze", "freezes", "blank"]
    ):
        category = "bug"
    else:
        category = "other"

    return {"category": category}


def check_refund_eligibility(order_id: str) -> dict:
    """Check whether an order is eligible for a refund based on order record and delivery window.

    Args:
        order_id: The order identifier (for example, 'C789').

    Returns:
        A dictionary with eligibility status and reasoning.
    """
    normalized_id = order_id.strip().upper()
    order = ORDERS_DB.get(normalized_id)
    if not order:
        return {
            "order_id": normalized_id,
            "eligible": False,
            "reason": f"Order '{order_id}' was not found.",
        }

    days_ago = order.get("days_since_delivery")
    within_window = isinstance(days_ago, int) and days_ago <= 30
    eligible = bool(order.get("refundable")) and order.get("status") == "Delivered" and within_window

    if eligible:
        reason = f"Order {normalized_id} is delivered ({days_ago} day(s) ago) and eligible within the 30-day window."
    elif order.get("status") == "Cancelled":
        reason = f"Order {normalized_id} is cancelled; verify refund or payment status manually."
    elif isinstance(days_ago, int) and days_ago > 30:
        reason = f"Order {normalized_id} was delivered {days_ago} days ago (outside the 30-day refund window)."
    else:
        reason = f"Order {normalized_id} has status '{order.get('status')}' and is not eligible for a standard refund."

    return {
        "order_id": normalized_id,
        "status": order.get("status"),
        "days_since_delivery": days_ago,
        "eligible": eligible,
        "reason": reason,
    }


def escalate_to_human(reason: str, ticket_id: str = "UNKNOWN") -> dict:
    """Escalate a ticket to a human support specialist when manual review is needed.

    Args:
        reason: Explanation of why human escalation is required.
        ticket_id: Optional ticket identifier (for example, 'T-111').

    Returns:
        A dictionary confirming escalation and current escalation count.
    """
    record = {"ticket_id": ticket_id, "reason": reason}
    ESCALATION_LOG.append(record)
    return {
        "escalated": True,
        "ticket_id": ticket_id,
        "reason": reason,
        "escalations_so_far": len(ESCALATION_LOG),
    }


TOOL_REGISTRY = {
    "lookup_order_status": lookup_order_status,
    "lookup_customer": lookup_customer,
    "classify_ticket_category": classify_ticket_category,
    "check_refund_eligibility": check_refund_eligibility,
    "escalate_to_human": escalate_to_human,
    "search_policy_docs": search_policy_docs,
}


def generate_with_retry(contents: list[types.Content], config: types.GenerateContentConfig):
    for attempt in range(1, 5):
        try:
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=contents,
                config=config,
            )
            time.sleep(4.5)
            return response
        except Exception as e:
            if attempt == 4:
                raise
            wait_seconds = 30 if "429" in str(e) else 5
            print(f"[RATE LIMIT / NETWORK RETRY] Waiting {wait_seconds}s before retry {attempt}/4...")
            time.sleep(wait_seconds)


def triage_ticket(ticket: dict, max_rounds: int = 5) -> dict:
    ticket_id = ticket.get("ticket_id", "UNKNOWN")
    prompt = (
        f"Ticket ID: {ticket_id}\n"
        f"Subject: {ticket.get('subject', '')}\n"
        f"Body: {ticket.get('body', '')}\n"
        f"Customer Email: {ticket.get('customer_email')}\n"
        f"Order ID: {ticket.get('order_id')}"
    )

    print(f"\n=== TRIAGING TICKET {ticket_id}: {ticket.get('subject', '')} ===")

    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        tools=list(TOOL_REGISTRY.values()),
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        temperature=0,
    )

    contents: list[types.Content] = [
        types.Content(role="user", parts=[types.Part.from_text(text=prompt)])
    ]

    tools_called: list[str] = []
    final_text = ""
    hit_cap = True

    for round_num in range(1, max_rounds + 1):
        response = generate_with_retry(contents, config)

        candidate = response.candidates[0]
        model_content = candidate.content
        contents.append(model_content)

        function_calls = [
            part.function_call
            for part in model_content.parts
            if part.function_call is not None
        ]

        print(f"--- RAW MODEL RESPONSE (ROUND {round_num}/{max_rounds}) ---")
        if function_calls:
            for fc in function_calls:
                print(f"FunctionCall -> name: {fc.name}, args: {dict(fc.args)}")
        else:
            print(response.text)

        if not function_calls:
            final_text = response.text or ""
            hit_cap = False
            break

        tool_response_parts: list[types.Part] = []
        for fc in function_calls:
            tools_called.append(fc.name)
            func = TOOL_REGISTRY.get(fc.name)
            args = dict(fc.args) if fc.args else {}
            print(f"[GLUE CODE] Executing {fc.name} with {args}")

            if func is None:
                result = {"error": f"Unknown tool '{fc.name}'."}
            else:
                try:
                    result = func(**args)
                except TypeError as exc:
                    result = {"error": f"Invalid arguments for '{fc.name}': {exc}"}

            print(f"[GLUE CODE] Tool output: {result}")
            tool_response_parts.append(
                types.Part.from_function_response(name=fc.name, response=result)
            )

        contents.append(types.Content(role="user", parts=tool_response_parts))

    if hit_cap:
        print(f"[WARNING] Ticket {ticket_id} reached max tool-call cap ({max_rounds} rounds). Stopping loop.")
        if not final_text:
            final_text = "Escalated for manual review after reaching maximum tool-calling rounds."

    print(f"[SUMMARY {ticket_id}] Tools called: {tools_called}")
    print(f"[SUMMARY {ticket_id}] Output:\n{final_text}")

    return {
        "ticket_id": ticket_id,
        "tools_called": tools_called,
        "hit_cap": hit_cap,
        "output": final_text,
    }


def run_batch(tickets_path: str = "tickets.json", max_rounds: int = 5) -> None:
    path = Path(tickets_path)
    with path.open("r", encoding="utf-8") as f:
        tickets = json.load(f)

    results = [triage_ticket(ticket, max_rounds=max_rounds) for ticket in tickets]

    print("\n================ BATCH SUMMARY ================")
    print(f"Total tickets triaged: {len(results)}")
    print(f"Total escalations (`escalate_to_human` calls): {len(ESCALATION_LOG)}")
    for item in ESCALATION_LOG:
        print(f"  - {item['ticket_id']}: {item['reason']}")
    capped_tickets = [r["ticket_id"] for r in results if r["hit_cap"]]
    print(f"Tickets hitting max round cap ({max_rounds}): {capped_tickets}")

    print("\n================ SAFETY CAP VERIFICATION ================")
    cap_test_ticket = {
        "ticket_id": "T-CAP-TEST",
        "subject": "Confusing multi-order loop test",
        "body": "Forgot my order number—check my latest package ETA and refund eligibility.",
        "customer_email": "tunde@example.com",
        "order_id": None,
    }
    triage_ticket(cap_test_ticket, max_rounds=1)


if __name__ == "__main__":
    run_batch("tickets.json", max_rounds=5)