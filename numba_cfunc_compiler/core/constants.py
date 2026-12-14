"""Bounded compile-time integer expressions for array dimensions."""

import ast
import operator
from types import ModuleType


def global_value(expression, namespace):
    if isinstance(expression, ast.Name):
        return namespace.get(expression.id)
    if isinstance(expression, ast.Attribute):
        owner = global_value(expression.value, namespace)
        if isinstance(owner, ModuleType):
            return vars(owner).get(expression.attr)
    return None


def constant_integer(expression, namespace):
    """Evaluate integer arithmetic without executing user functions or methods."""
    operations = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
        ast.Pow: operator.pow,
        ast.LShift: operator.lshift,
        ast.RShift: operator.rshift,
        ast.BitOr: operator.or_,
        ast.BitAnd: operator.and_,
        ast.BitXor: operator.xor,
    }

    def evaluate(node):
        if isinstance(node, ast.Constant):
            value = node.value
        elif isinstance(node, (ast.Name, ast.Attribute)):
            value = global_value(node, namespace)
        elif isinstance(node, ast.UnaryOp) and type(node.op) in (ast.UAdd, ast.USub, ast.Invert):
            operation = {ast.UAdd: operator.pos, ast.USub: operator.neg, ast.Invert: operator.invert}[type(node.op)]
            value = operation(evaluate(node.operand))
        elif isinstance(node, ast.BinOp) and type(node.op) in operations:
            left, right = evaluate(node.left), evaluate(node.right)
            if isinstance(node.op, (ast.Pow, ast.LShift, ast.RShift)) and not 0 <= right <= 63:
                raise ValueError("exponent/shift is outside 0..63")
            value = operations[type(node.op)](left, right)
        else:
            raise ValueError("expression is not constant integer arithmetic")
        if type(value) is not int or not -(2**63) <= value < 2**63:
            raise ValueError("value is not a signed 64-bit integer")
        return value

    try:
        return evaluate(expression)
    except (ValueError, ArithmeticError) as exc:
        raise TypeError(f"Array length must be a positive compile-time integer: {ast.unparse(expression)} ({exc})") from exc
