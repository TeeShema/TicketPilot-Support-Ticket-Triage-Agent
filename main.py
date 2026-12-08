import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

ORDERS_DB = {
    "A123": {"order_id": "A123", "status": "Shipped", "eta": "Tomorrow"},
    "B456": {"order_id": "B456", "status": "Processing", "eta": "3-5 business days"},
    "C789": {"order_id": "C789", "status": "Delivered", "eta": "Delivered yesterday"},
    "D321": {"order_id": "D321", "status": "Out for Delivery", "eta": "Today by 6:00 PM"},
    "E654": {"order_id": "E654", "status": "Delayed", "eta": "2 additional business days"},
    "F987": {"order_id": "F987", "status": "Cancelled", "eta": "N/A"},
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


TOOL_REGISTRY = {
    "lookup_order_status": lookup_order_status,
    "lookup_customer": lookup_customer,
}


def run_agent(prompt: str) -> None:
    print(f"\n=== USER PROMPT: {prompt} ===")

    config = types.GenerateContentConfig(
        tools=[lookup_order_status, lookup_customer],
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        temperature=0,
    )

    contents: list[types.Content] = [
        types.Content(role="user", parts=[types.Part.from_text(text=prompt)])
    ]

    turn = 1
    while True:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=contents,
            config=config,
        )

        candidate = response.candidates[0]
        model_content = candidate.content
        contents.append(model_content)

        function_calls = [
            part.function_call
            for part in model_content.parts
            if part.function_call is not None
        ]

        print(f"--- RAW MODEL RESPONSE (TURN {turn}) ---")
        if function_calls:
            for fc in function_calls:
                print(f"FunctionCall -> name: {fc.name}, args: {dict(fc.args)}")
        else:
            print(response.text)

        if not function_calls:
            print("--- ASSISTANT FINAL ANSWER ---")
            print(response.text)
            break

        tool_response_parts: list[types.Part] = []
        for fc in function_calls:
            func = TOOL_REGISTRY.get(fc.name)
            args = dict(fc.args) if fc.args else {}
            print(f"[GLUE CODE] Executing {fc.name} with {args}")

            if func is None:
                result = {"error": f"Unknown tool '{fc.name}'."}
            else:
                result = func(**args)

            print(f"[GLUE CODE] Tool output: {result}")
            tool_response_parts.append(
                types.Part.from_function_response(name=fc.name, response=result)
            )

        contents.append(types.Content(role="user", parts=tool_response_parts))
        turn += 1


if __name__ == "__main__":
    run_agent("What is the status of order A123?")
    run_agent("Can you check order Z999 for me?")
    run_agent(
        "Look up customer ada@example.com, find their latest order ID, and tell me its shipping status and ETA."
    )