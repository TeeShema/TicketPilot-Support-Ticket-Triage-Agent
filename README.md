# Week 1: LLM Tool Calling with Gemini API

A beginner AI engineering project demonstrating how Large Language Models use **function calling (tool use)** to retrieve real-time data from a Python function instead of guessing.

## What is a Tool Call?

LLMs cannot directly run code or access private databases on their own. **Tool calling** is a 4-step relay between the model and your application:

1. **Tool Definition:** You pass a Python function (with type hints and a clear docstring) to the model so it knows what tools exist and what arguments they expect.
2. **Tool Request:** When a user asks a question that requires external data (e.g., *"What's the status of order A123?"*), the model replies with a structured `FunctionCall` request instead of plain text.
3. **Local Execution (Glue Code):** Your Python script reads the requested function name and arguments, runs the actual Python function locally, and captures the dictionary output.
4. **Final Grounded Answer:** Your script sends the function's output back to the model, which uses those real facts to write a natural-language answer.

## Project Structure

- `main.py` — Defines the `lookup_order_status` tool, disables automatic execution to inspect raw tool calls, runs the manual glue-code execution loop, and tests both valid (`A123`) and invalid (`Z999`) order IDs.
- `.gitignore` — Excludes `.env` and `venv/` so secret API keys are never committed to Git.
- `.env` *(local only)* — Stores `GEMINI_API_KEY`.

## How to Run

1. **Clone the repository:**
   ```bash
   git clone <your-repo-url>
   cd tool-calling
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
   Create a `.env` file in the project root and add your free key from [Google AI Studio](https://aistudio.google.com/):
   ```env
   GEMINI_API_KEY=your_api_key_here
   ```

5. **Run the script:**
   ```bash
   python main.py
   ```