"""Preflight runner for teacher-authored NumPy operators.

The callable receives copied factor dictionaries and must return a copied
factor dictionary. The AST checks are a guard against accidental unsupported
syntax, not a security boundary: Python introspection and the exposed NumPy
module can reach capabilities beyond the apparent builtins. Never execute
untrusted proposals in the main process. Use ``BubblewrapOperatorRunner`` for
Linux execution with namespace and resource isolation, or a separately
reviewed container runner.
"""

from __future__ import annotations

import ast
from typing import Mapping

import numpy as np


_FORBIDDEN = (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.With, ast.Try, ast.Lambda)


def run_operator(source: str, factors: Mapping[str, tuple[np.ndarray, np.ndarray]]) -> dict:
    tree = ast.parse(source, mode="exec")
    if any(isinstance(node, _FORBIDDEN) for node in ast.walk(tree)):
        raise ValueError("operator contains a forbidden syntax construct")
    code = compile(tree, "teacher_operator.py", "exec")
    namespace = {"np": np, "__builtins__": {"len": len, "range": range, "min": min, "max": max}}
    exec(code, namespace, namespace)
    operator = namespace.get("operate")
    if not callable(operator):
        raise ValueError("operator source must define operate(factors)")
    copied = {k: (a.copy(), b.copy()) for k, (a, b) in factors.items()}
    result = operator(copied)
    if not isinstance(result, dict) or result.keys() != factors.keys():
        raise ValueError("operator must return the same module keys")
    for name, (a, b) in result.items():
        if not isinstance(a, np.ndarray) or not isinstance(b, np.ndarray) or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError(f"invalid result for {name}")
        expected_a, expected_b = factors[name]
        if a.shape != expected_a.shape or b.shape != expected_b.shape:
            raise ValueError(f"invalid factor shape for {name}")
    return result
