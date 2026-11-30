import ast
import json
import math
import os
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web with Tavily for current information about a query.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query.",
                    }
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Calculate a basic arithmetic expression.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "An arithmetic expression, such as 2 * (3 + 4).",
                    }
                },
                "required": ["expression"],
                "additionalProperties": False,
            },
        },
    },
]


def web_search(query: str) -> str:
    """Search Tavily and return its answer and source snippets."""
    api_key = os.getenv("TAVILY_API_KEY") or os.getenv("TABILY_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Missing Tavily API key. Set TAVILY_API_KEY in .env."
        )

    payload = json.dumps(
        {
            "api_key": api_key,
            "query": query,
            "search_depth": "basic",
            "max_results": 5,
            "include_answer": True,
        }
    ).encode("utf-8")
    request = Request(
        "https://api.tavily.com/search",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urlopen(request, timeout=30) as response:
            data = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        details = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Tavily request failed ({exc.code}): {details}") from exc
    except URLError as exc:
        raise RuntimeError(f"Could not reach Tavily: {exc.reason}") from exc

    sections = []
    answer = data.get("answer")
    if answer:
        sections.append(f"Tavily answer: {answer}")

    for result in data.get("results", []):
        sections.append(
            f"- {result.get('title', 'Untitled')}\n"
            f"  {result.get('content', '')}\n"
            f"  Source: {result.get('url', '')}"
        )
    return "\n\n".join(sections) if sections else "Tavily returned no results."


_BINARY_OPERATORS = {
    ast.Add: lambda left, right: left + right,
    ast.Sub: lambda left, right: left - right,
    ast.Mult: lambda left, right: left * right,
    ast.Div: lambda left, right: left / right,
}
_UNARY_OPERATORS = {
    ast.UAdd: lambda value: value,
    ast.USub: lambda value: -value,
}


def _evaluate_arithmetic(node: ast.AST) -> int | float:
    if isinstance(node, ast.Expression):
        return _evaluate_arithmetic(node.body)
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
        left = _evaluate_arithmetic(node.left)
        right = _evaluate_arithmetic(node.right)
        return _BINARY_OPERATORS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
        return _UNARY_OPERATORS[type(node.op)](_evaluate_arithmetic(node.operand))
    raise ValueError("Only numbers, parentheses, and +, -, *, / are supported.")


def calculate(expression: str) -> str:
    """Safely evaluate basic arithmetic without executing arbitrary Python."""
    if len(expression) > 200:
        raise ValueError("Expression is too long.")

    try:
        tree = ast.parse(expression, mode="eval")
        if sum(1 for _ in ast.walk(tree)) > 100:
            raise ValueError("Expression is too complex.")
        result = _evaluate_arithmetic(tree)
        if isinstance(result, float) and not math.isfinite(result):
            raise ValueError("The result is not a finite number.")
        return str(result)
    except (SyntaxError, ZeroDivisionError, OverflowError) as exc:
        raise ValueError(f"Cannot calculate expression: {exc}") from exc


def run_tool(name: str, arguments_json: str) -> str:
    """Validate and execute one of the registered tools."""
    try:
        arguments = json.loads(arguments_json)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Tool arguments were not valid JSON: {exc}") from exc

    if not isinstance(arguments, dict):
        raise ValueError("Tool arguments must be a JSON object.")

    if name == "web_search":
        query = arguments.get("query")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("web_search requires a non-empty string query.")
        return web_search(query.strip())

    if name == "calculate":
        expression = arguments.get("expression")
        if not isinstance(expression, str) or not expression.strip():
            raise ValueError("calculate requires a non-empty string expression.")
        return calculate(expression.strip())

    raise ValueError(f"Unknown tool requested by the model: {name}")
