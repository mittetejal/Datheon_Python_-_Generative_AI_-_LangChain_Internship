"""Small tools exposed to the Gemini function-calling agent."""
import ast
import operator
from pathlib import Path

SAFE_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _safe_math(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in SAFE_OPERATORS:
        left, right = _safe_math(node.left), _safe_math(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 8:
            raise ValueError("Exponent is too large.")
        return SAFE_OPERATORS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in SAFE_OPERATORS:
        return SAFE_OPERATORS[type(node.op)](_safe_math(node.operand))
    raise ValueError("Only basic arithmetic is allowed.")


def calculate(expression: str) -> str:
    """Evaluate arithmetic without using eval()."""
    tree = ast.parse(expression, mode="eval")
    return str(_safe_math(tree.body))


def web_search(query: str) -> str:
    """Return a short set of public web search results."""
    try:
        from ddgs import DDGS
    except ImportError as exc:
        raise RuntimeError("Install the project requirements to use web search.") from exc
    with DDGS() as search:
        results = list(search.text(query, max_results=5))
    if not results:
        return "No search results found."
    return "\n\n".join(
        f"Title: {item.get('title', '')}\nURL: {item.get('href', '')}\nSnippet: {item.get('body', '')}"
        for item in results
    )


def read_local_file(filename: str) -> str:
    """Read only TXT, MD or CSV files stored under sample_files/."""
    base = Path(__file__).resolve().parents[1] / "sample_files"
    base.mkdir(exist_ok=True)
    requested = Path(filename)
    if not filename.strip() or requested.is_absolute():
        raise ValueError("Provide a file name located inside sample_files.")
    target = (base / requested).resolve()
    if base.resolve() not in target.parents:
        raise ValueError("Access denied: choose a file inside sample_files.")
    if not target.exists() or not target.is_file():
        return "File not found. Add the file to the sample_files folder."
    if target.suffix.lower() not in {".txt", ".md", ".csv"}:
        raise ValueError("Only TXT, MD, and CSV files are supported.")
    return target.read_text(encoding="utf-8", errors="replace")[:12000]
