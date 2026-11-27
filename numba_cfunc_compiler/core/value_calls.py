"""Recognize value-only calls without stripping source metadata from helpers."""

import ast
import builtins
import math
from types import ModuleType

import numpy as np

_BUILTINS = (float, int, bool, complex, min, max, abs, round, pow, range)


def value_callable_name(value):
    for builtin in _BUILTINS:
        if value is builtin:
            return f"__ncc_value_call_builtin_{builtin.__name__}"
    if isinstance(value, np.ufunc) and vars(np).get(value.__name__) is value:
        return f"__ncc_value_call_numpy_{value.__name__}"
    if isinstance(value, type) and issubclass(value, np.number) and vars(np).get(value.__name__) is value:
        return f"__ncc_value_call_numpy_{value.__name__}"
    if callable(value):
        for name, candidate in vars(math).items():
            if value is candidate:
                return f"__ncc_value_call_math_{name}"
    return None


def is_value_callable(value):
    return value_callable_name(value) is not None


def resolve_value_callable(expression, namespace, local_names):
    if isinstance(expression, ast.Name):
        if expression.id in local_names:
            return None
        value = namespace.get(expression.id, getattr(builtins, expression.id, None))
    elif isinstance(expression, ast.Attribute):
        path = []
        root = expression
        while isinstance(root, ast.Attribute):
            path.append(root.attr)
            root = root.value
        if not isinstance(root, ast.Name) or root.id in local_names:
            return None
        value = namespace.get(root.id)
        for attribute in reversed(path):
            if not isinstance(value, ModuleType):
                return None
            value = vars(value).get(attribute)
    else:
        return None
    return value if is_value_callable(value) else None
