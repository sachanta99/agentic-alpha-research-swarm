"""One formatter for every number shown to a reader, so the number guard can check them."""

from __future__ import annotations

import ast
import operator
from collections.abc import Mapping


def fmt(value: float | None, unit: str | None) -> str:
    if value is None:
        return "n/a"
    if unit == "pct":
        return f"{value * 100:.1f}%"
    if unit == "x":
        return f"{value:.1f}x"
    if unit == "ratio":
        return f"{value:.2f}"
    if unit == "USD/share" or unit == "USD/shares":
        return f"${value:,.2f}"
    if unit == "USD":
        return usd(value)
    if unit == "Percent":
        return f"{value:.2f}%"
    return f"{value:,.2f}"


def usd(value: float) -> str:
    sign = "-" if value < 0 else ""
    v = abs(value)
    if v >= 1e12:
        return f"{sign}${v / 1e12:.2f}T"
    if v >= 1e9:
        return f"{sign}${v / 1e9:.1f}B"
    if v >= 1e6:
        return f"{sign}${v / 1e6:.1f}M"
    return f"{sign}${v:,.0f}"


_OPS: dict[type, object] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def eval_expr(expr: str, values: Mapping[str, float]) -> float:
    """Evaluate arithmetic over named values (evidence ids). No calls, no attributes."""

    def ev(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id not in values:
                raise KeyError(node.id)
            return float(values[node.id])
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            op = _OPS[type(node.op)]
            return float(op(ev(node.left), ev(node.right)))  # type: ignore[operator]
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            op = _OPS[type(node.op)]
            return float(op(ev(node.operand)))  # type: ignore[operator]
        raise ValueError(f"Unsupported expression element: {ast.dump(node)}")

    return ev(ast.parse(expr, mode="eval"))


def expr_names(expr: str) -> list[str]:
    return sorted({n.id for n in ast.walk(ast.parse(expr, mode="eval")) if isinstance(n, ast.Name)})
