"""Bounded integer expressions and owned snapshots of global dictionaries."""

import ast
import operator
from types import ModuleType


def global_value(expression, namespace, local_names=()):
    if isinstance(expression, ast.Name) and expression.id not in local_names:
        return namespace.get(expression.id)
    if isinstance(expression, ast.Attribute):
        owner = global_value(expression.value, namespace, local_names)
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


def freeze_global_dicts(tree, start_body, stop_body, namespace, factory, metadata, call_globals):
    """Give each referenced mapping a read-only, per-instance START/STOP plan."""
    from numba_cfunc_compiler.core.variable_access import ConstantAccess
    from numba_cfunc_compiler.extension.callback_components import CallbackComponentId
    from numba_cfunc_compiler.numba_methods import _local_names
    from numba_cfunc_compiler.types.factory import HostTypeFactory
    from numba_cfunc_compiler.types.markers import DictTypeMarker

    local = _local_names(tree) | set(factory.variable_by_name)
    for statement in (*start_body, *stop_body):
        local.update(node.id for node in ast.walk(statement) if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load))
    snapshots = {}

    class Freeze(ast.NodeTransformer):
        def visit_Name(self, node):
            return self.freeze(node)

        def visit_Attribute(self, node):
            frozen = self.freeze(node)
            return self.generic_visit(node) if frozen is node else frozen

        def freeze(self, node):
            if not isinstance(node.ctx, ast.Load):
                return node
            value = global_value(node, namespace, local)
            if not isinstance(value, dict):
                return node
            path = ast.unparse(node)
            if path not in snapshots:
                if not value:
                    raise TypeError(f"Cannot infer types for empty global dict '{path}'; pass an annotated NumbaDict constant")
                snapshot = dict(value)
                key_types = {type(key) for key in snapshot}
                value_types = {type(item) for item in snapshot.values()}
                if len(key_types) != 1 or len(value_types) != 1 or not (key_types | value_types) <= {int, float, bool}:
                    raise TypeError(f"Global dict '{path}' requires homogeneous primitive keys and values")
                marker = DictTypeMarker(next(iter(key_types)), next(iter(value_types)))
                name = f"__ncc_global_dict_{len(snapshots)}"
                variable = ConstantAccess(HostTypeFactory.resolve(marker), name, snapshot)
                factory.add_variable(variable, component=CallbackComponentId.CONSTANT)
                slots = len(metadata["state_values"])
                plan = variable.prepare_plan(call_globals, slots)
                metadata["state_values"] += (0,) * plan.state_slots
                metadata["constant_container_indices"] += tuple(range(slots, slots + plan.state_slots))
                snapshots[path] = name
            return ast.copy_location(ast.Name(id=snapshots[path], ctx=ast.Load()), node)

    freezer = Freeze()
    freezer.visit(tree)
    for statement in (*start_body, *stop_body):
        freezer.visit(statement)
