"""Kısıtlı ifade değerlendiricisi. eval() KULLANMAZ.

İzin verilenler: kolon adı (Name), sayı, unary +/-, ikili + - * /,
ve tek argümanlı log1p / sqrt / abs. Attribute, subscript, import, lambda vb. reddedilir.
"""
from __future__ import annotations

import ast
import operator

import numpy as np
import pandas as pd


class FeatureError(ValueError):
    """Kullanıcı tanımlı değişken hatası."""


_BINOPS = {ast.Add: operator.add, ast.Sub: operator.sub,
           ast.Mult: operator.mul, ast.Div: operator.truediv}
_FUNCS = {"log1p": np.log1p, "sqrt": np.sqrt, "abs": np.abs}
MAX_EXPR_LEN = 200


def eval_expression(expr: str, df: pd.DataFrame) -> pd.Series:
    if not isinstance(expr, str) or not expr.strip():
        raise FeatureError("Boş ifade")
    if len(expr) > MAX_EXPR_LEN:
        raise FeatureError("İfade çok uzun")
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError as exc:
        raise FeatureError(f"Sözdizimi hatası: {expr}") from exc
    try:
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            value = _ev(tree.body, df)
    except ZeroDivisionError as exc:
        raise FeatureError(f"Sıfıra bölme: {expr}") from exc
    if isinstance(value, pd.Series):
        result = value.astype("float64")
    else:
        result = pd.Series(float(value), index=df.index, dtype="float64")
    return result.replace([np.inf, -np.inf], np.nan)


def _ev(node: ast.AST, df: pd.DataFrame):
    if isinstance(node, ast.Name):
        if node.id not in df.columns:
            raise FeatureError(f"Kolon bulunamadı: {node.id}")
        return pd.to_numeric(df[node.id], errors="coerce").astype("float64")
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        v = _ev(node.operand, df)
        return v if isinstance(node.op, ast.UAdd) else -v
    if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
        return _BINOPS[type(node.op)](_ev(node.left, df), _ev(node.right, df))
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id in _FUNCS and len(node.args) == 1 and not node.keywords):
        return _FUNCS[node.func.id](_ev(node.args[0], df))
    raise FeatureError("İzin verilmeyen ifade öğesi")
