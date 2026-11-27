"""Host-owned state remains observable after Numba IR inlining and DCE."""

import ast
import ctypes

import pytest
from numba.extending import register_jitable

from numba_cfunc_compiler.api import NumbaArray, NumbaDict, NumbaList, State, create_new_array, create_new_dict, create_new_list, numba_method
from numba_cfunc_compiler.types.factory import HostTypeFactory
from tests.harness import CompiledNode, Signal, compile_function, numba_node, setup_standalone_context
from tests.test_structs import Quote, TypedQuoteType


@register_jitable(inline="always")
def identity(value):
    # Even an unrelated inline call triggers Numba's dead-code elimination.
    return value


@numba_node
def direct_dict(key: Signal[int], value: Signal[int]) -> Signal[int]:
    values: State[NumbaDict] = create_new_dict(int, int)
    writer = values
    reader = values
    total = reader.get(key, 0) + value
    writer[key] = total
    return identity(total)


@numba_node
def direct_array(key: Signal[int], value: Signal[int]) -> Signal[int]:
    values: State[NumbaArray] = create_new_array(int, 2)
    writer = values
    reader = values
    total = reader[key] + value
    writer[key] = total
    return identity(total)


@numba_node
def direct_list(key: Signal[int], value: Signal[int]) -> Signal[int]:
    values: State[NumbaList] = create_new_list(int)
    writer = values
    reader = values
    total = reader[key] + value
    writer[key] = total
    return identity(total)


@pytest.mark.parametrize(
    ("function", "start"),
    [(direct_dict, "pass"), (direct_array, "pass"), (direct_list, "values.append(0)\nvalues.append(0)")],
)
def test_direct_writes_survive_unrelated_inlining(function, start):
    result = compile_function(function, call_globals={"identity": identity}, start_body=ast.parse(start).body)
    node = CompiledNode(result, input_types=[int, int]).start()
    try:
        assert [node.execute(values) for values in [(1, 1), (0, 2), (1, 3)]] == [(1, True), (2, True), (4, True)]
    finally:
        node.stop()


@numba_node
def branch_and_loop(key: Signal[int], value: Signal[int]) -> Signal[int]:
    positive: State[NumbaDict] = create_new_dict(int, int)
    negative: State[NumbaDict] = create_new_dict(int, int)
    if value > 0:
        alias = positive
    else:
        alias = negative
    total = alias.get(key, 0)
    for _ in range(2):
        total += value
        alias[key] = total
    return identity(total)


def test_aliases_through_branches_and_loops():
    node = CompiledNode(compile_function(branch_and_loop, call_globals={"identity": identity}), input_types=[int, int]).start()
    try:
        assert [node.execute(values)[0] for values in [(1, 1), (1, -2), (1, 3), (1, -4)]] == [2, -4, 8, -12]
    finally:
        node.stop()


@numba_method
def write_item(values, key, value):
    alias = values
    alias[key] = value


def test_start_and_stop_writes():
    result = compile_function(
        direct_dict,
        call_globals={"identity": identity, "write_item": write_item},
        start_body=ast.parse("write_item(values, 1, 10)").body,
    )
    node = CompiledNode(result, input_types=[int, int]).start()
    try:
        assert node.execute([1, 2]) == (12, True)
    finally:
        node.stop()

    result = compile_function(
        direct_array,
        call_globals={"identity": identity, "write_item": write_item},
        start_body=ast.parse("write_item(values, 1, 10)").body,
        stop_body=ast.parse("write_item(values, 1, 20)").body,
    )
    node = CompiledNode(result, input_types=[int, int]).start()
    try:
        assert node.execute([1, 2]) == (12, True)
    finally:
        node.stop()
    assert ctypes.cast(node._state[0], ctypes.POINTER(ctypes.c_int64))[1] == 20


@numba_method
def update_quote(quote, value):
    alias = quote
    alias.count = value


@numba_node
def struct_and_copy(value: Signal[int]) -> Signal[int]:
    quote: State[Quote] = None
    counter: State[int] = 0
    snapshot = counter
    previous = quote.count
    counter = value
    update_quote(quote, value)
    return identity(previous + snapshot)


def test_borrowed_struct_and_copied_scalar():
    with setup_standalone_context():
        HostTypeFactory.register(TypedQuoteType, priority=0)
    node = CompiledNode(compile_function(struct_and_copy, call_globals={"identity": identity}), input_types=[int]).start()
    try:
        assert [node.execute([value])[0] for value in (1, 2, 3)] == [0, 2, 4]
    finally:
        node.stop()
