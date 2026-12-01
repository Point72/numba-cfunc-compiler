"""Compile-time dimensions and explicitly passed dictionary constants."""

import ast
import types

import pytest
from numba.core.errors import TypingError

from numba_cfunc_compiler.api import NumbaArray, NumbaDict, State, create_new_array, numba_method
from tests.harness import CompiledNode, Signal, compile_function, numba_node
from tests.test_callback_errors import StatusNode
from tests.test_compilation_cache import cache_config

DIMENSIONS = types.ModuleType("dimensions")
DIMENSIONS.WINDOW = 2


@numba_node
def sized_array(value: Signal[int], extra: int = 1) -> Signal[int]:
    values: State[NumbaArray] = create_new_array(int, 2 * DIMENSIONS.WINDOW + extra)
    values[-1] += value
    return values[-1] + len(values)


def test_array_dimensions_use_constant_expressions(monkeypatch):
    first = compile_function(sized_array)
    node = CompiledNode(first, [int]).start()
    assert node.execute([3]) == (8, True)
    assert node.execute([4]) == (12, True)
    assert compile_function(sized_array, extra=2).semantic_key != first.semantic_key
    monkeypatch.setattr(DIMENSIONS, "WINDOW", 3)
    changed = compile_function(sized_array)
    assert changed.semantic_key != first.semantic_key
    assert CompiledNode(changed, [int]).start().execute([3]) == (10, True)


@pytest.mark.parametrize("expression", ["value + 1", "True", "2 ** 1000", "1 // 0", "-2", "1.5", "len((1, 2))"])
def test_invalid_array_dimensions(expression):
    from numba_cfunc_compiler.types.builtin.array.host import ArrayHostType

    with pytest.raises(TypeError, match="Array length"):
        ArrayHostType._parse_new_array(ast.parse(f"create_new_array(int, {expression})", mode="eval").body, {})


@numba_method
def lookup_value(mapping, key):
    return mapping.get(key, 0)


@numba_node
def constant_lookup(value: Signal[int], values: NumbaDict[int, int]) -> Signal[int]:
    ordered = 0
    for key in values:
        ordered = ordered * 10 + key
    return ordered + lookup_value(values, value)


@numba_node
def mutate_lookup(value: Signal[int], values: NumbaDict[int, int]) -> Signal[int]:
    alias = values
    alias[1] = value
    return alias[1]


def test_dict_constant_is_owned_readonly_and_keyed(tmp_path):
    mapping = {2: 20, 1: 10}
    with cache_config(directory=str(tmp_path)):
        first = compile_function(constant_lookup, values=mapping)
        cached = compile_function(constant_lookup, values=mapping)
        assert first.semantic_key == cached.semantic_key
        assert cached.compiled_func is None
        node = StatusNode(cached, [int]).start()
        assert node.execute([1]) == (31, True)
        mapping[1] = 99
        assert node.execute([1]) == (31, True)
        changed = compile_function(constant_lookup, values=mapping)
        assert changed.semantic_key != first.semantic_key
        other = StatusNode(changed, [int]).start()
        try:
            assert other.execute([1]) == (120, True)
        finally:
            other.stop()
        node.stop()
        assert all(node._state[index] is None for index in cached.constant_container_indices)
        node.start()
        assert node.execute([2]) == (41, True)
        node.stop()
        reordered = dict(reversed(list(mapping.items())))
        assert compile_function(constant_lookup, values=reordered).semantic_key != changed.semantic_key

    with pytest.raises(TypingError, match="read.only|readonly"):
        compile_function(mutate_lookup, values=mapping)
