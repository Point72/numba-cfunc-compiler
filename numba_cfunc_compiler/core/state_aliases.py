"""Expose borrowed state bindings to Numba's alias analysis before inlining."""

import ast

from numba.core import ir_utils
from numba.extending import intrinsic

from numba_cfunc_compiler.core.names import INTERNAL_PREFIX, bind_state_name, state_store_name
from numba_cfunc_compiler.types.policy import ValueSemantics

EXTERNAL_STATE_NAME = INTERNAL_PREFIX + "external_state"


@intrinsic
def external_state(typingctx, value):
    """Identity operation whose result refers to host-visible state storage."""
    sig = value(value)

    def codegen(context, builder, signature, args):
        return args[0]

    return sig, codegen


def _external_state_alias(lhs, args, alias_map, arg_aliases):
    # Numba's DCE must retain stores even without a later read in this callback.
    # Ordinary assignments and inlined helper arguments propagate this marker.
    arg_aliases.add(lhs)


# Numba identifies intrinsics by definition name/module. A dedicated marker
# avoids conflating the several copied/borrowed intrinsics all named "bind".
ir_utils.alias_func_extensions[("external_state", __name__)] = _external_state_alias


class MarkBorrowedState(ast.NodeTransformer):
    """Mark bindings and whole-object replacements, leaving copies untouched.

    Emit the marker directly in the callback AST. An inline wrapper can move
    the marker into a later block, after users in Numba's alias-analysis order.
    """

    def __init__(self, payloads):
        self.functions = {
            function(name)
            for name, payload in payloads.items()
            if payload.semantics is ValueSemantics.BORROWED_VIEW
            for function in (bind_state_name, state_store_name)
        }

    def visit_Call(self, node):
        self.generic_visit(node)
        if isinstance(node.func, ast.Name) and node.func.id in self.functions:
            return ast.copy_location(ast.Call(func=ast.Name(id=EXTERNAL_STATE_NAME, ctx=ast.Load()), args=[node], keywords=[]), node)
        return node
