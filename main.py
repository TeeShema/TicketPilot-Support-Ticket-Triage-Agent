import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
client = genai.Client()

ORDERS_DB = {
    "A123": {"status": "Shipped", "carrier": "DHL", "eta": "2026-12-10"},
    "B456": {"status": "Processing", "carrier": "Pending", "eta": "2026-12-12"},
    "C789": {"status": "Delivered", "carrier": "FedEx", "delivered_on": "2026-12-05"},
    "D101": {"status": "Out for Delivery", "carrier": "UPS", "eta": "Today by 6 PM"},
    "E202": {"status": "Cancelled", "reason": "Customer requested cancellation"},
}


def lookup_order_status(order_id: str) -> dict:
    """Look up the current shipping status of an order by its order ID.

    Args:
        order_id: The unique alphanumeric identifier for the order (e.g., 'A123').

    Returns:
        A dictionary containing the order status details, or an error message if not found.
    """
    order = ORDERS_DB.get(order_id.strip().upper())
    if order:
        return {"order_id": order_id.upper(), **order}
    return {"order_id": order_id, "error": "Order not found"}

def run_agent(user_prompt: str):
    print(f"\n{'='*50}")
    print(f"USER: {user_prompt}")
    print(f"{'='*50}")

    config = types.GenerateContentConfig(
        tools=[lookup_order_status],
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        temperature=0.0,
    )

    contents = [
        types.Content(role="user", parts=[types.Part.from_text(text=user_prompt)])
    ]

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=contents,
        config=config,
    )

    print("\n--- RAW MODEL RESPONSE (TURN 1) ---")
    print(response.candidates[0].content)

    if response.function_calls:
        contents.append(response.candidates[0].content)

        tool_response_parts = []
        for tool_call in response.function_calls:
            func_name = tool_call.name
            func_args = tool_call.args
            print(f"\n[GLUE CODE] Model requested: {func_name}({func_args})")

            if func_name == "lookup_order_status":
                result = lookup_order_status(**func_args)
            else:
                result = {"error": f"Unknown tool: {func_name}"}

            print(f"[GLUE CODE] Tool returned: {result}")

            tool_response_parts.append(
                types.Part.from_function_response(
                    name=func_name,
                    response=result,
                )
            )

        contents.append(types.Content(role="user", parts=tool_response_parts))

        final_response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=contents,
            config=config,
        )
        print(f"\nASSISTANT FINAL ANSWER:\n{final_response.text}")
    else:
        print(f"\nASSISTANT DIRECT ANSWER:\n{response.text}")


if __name__ == "__main__":
    run_agent("What's the status of order A123?")
    run_agent("Can you check on order Z999 for me?")