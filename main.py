import argparse
import json
import os
import sys

from dotenv import load_dotenv
from groq import Groq

from agent import TOOLS, run_tool

MODEL = "openai/gpt-oss-120b"
MAX_TOOL_ROUNDS = 8


def answer_query(client: Groq, query: str) -> str:
    messages = [
        {
            "role": "system",
            "content": (
                "Answer the user clearly and accurately. Use web_search for questions "
                "requiring current or factual web information, and calculate for "
                "arithmetic. For web answers, use readable Markdown and include source "
                "links when available."
            ),
        },
        {"role": "user", "content": query},
    ]

    for iteration in range(1, MAX_TOOL_ROUNDS + 1):
        print(f"\n--- Iteration {iteration} ---")
        completion = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
        )
        assistant_message = completion.choices[0].message
        messages.append(assistant_message)

        if not assistant_message.tool_calls:
            return assistant_message.content or "The model returned an empty answer."

        print(f"LLM requested {len(assistant_message.tool_calls)} tool(s)")
        for tool_call in assistant_message.tool_calls:
            print(f"Tool: {tool_call.function.name}")
            try:
                arguments = tool_call.function.arguments
                print(f"Arguments: {json.loads(arguments)}")
                result = run_tool(
                    tool_call.function.name,
                    arguments,
                )
            except (json.JSONDecodeError, ValueError, RuntimeError) as exc:
                result = f"Tool error: {exc}"

            print("Tool result received.")
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result,
                }
            )

    raise RuntimeError(
        f"The model did not finish after {MAX_TOOL_ROUNDS} tool-call rounds."
    )


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(
        description="Ask the Groq assistant to search the web or calculate."
    )
    parser.add_argument(
        "query",
        nargs="*",
        help="The question or request to send to the assistant.",
    )
    args = parser.parse_args()
    query = " ".join(args.query).strip() if args.query else input("Ask: ").strip()
    if not query:
        parser.error("Provide a non-empty query.")

    groq_api_key = os.getenv("GROQ_API_KEY")
    if not groq_api_key:
        print("Missing GROQ_API_KEY. Set it in your .env file.", file=sys.stderr)
        return 1

    try:
        client = Groq(api_key=groq_api_key)
        final_answer = answer_query(client, query)
        print("\nFINAL ANSWER:\n")
        print(final_answer)
    except Exception as exc:
        print(f"Assistant request failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
