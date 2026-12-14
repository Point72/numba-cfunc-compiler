"""Porting regressions for value calls, postponed annotations, and output labels."""

from __future__ import annotations

import math
from math import floor as floor_value
from typing import Annotated, get_args

import numpy as np
import pytest

from numba_cfunc_compiler.api import State, numba_method, set_output
from numba_cfunc_compiler.core.analysis import FunctionAnalyzer, OutputAnalysis
from numba_cfunc_compiler.core.annotations import resolve_signature
from numba_cfunc_compiler.core.compile import create_compiled_func
from numba_cfunc_compiler.core.context import CompilationContext
from numba_cfunc_compiler.core.defaults import register_all
from numba_cfunc_compiler.extension.callback_components import ComponentRegistry
from tests.harness import CompiledNode, Signal, SignalComponent, SignalInputHandler, compile_function, numba_node


@numba_method
def scalar_helper(value, total):
    return float(value) + int(total) + min(value, total) + max(value, total) + math.sqrt(value) + floor_value(total) + np.sqrt(value)


@numba_node
def scalar_values(value: Signal[float]) -> Signal[float]:
    total: State[float] = 0.0
    count: State[int] = 0
    total += value
    count += 1
    return scalar_helper(value, total) + float(count) + np.float64(value) + float(total) + min(count, 2)


@numba_node
def preserves_metadata(value: Signal[int]) -> Signal[int]:
    alias = value
    number = int(alias)
    return number + int(alias.valid()) + int(alias.ticked())


def test_scalar_state_and_signals_in_numeric_calls():
    compiled = CompiledNode(compile_function(scalar_values, call_globals=globals()), [float]).start()
    try:
        for value, total, count in ((4.0, 4.0, 1), (9.0, 13.0, 2)):
            expected = scalar_helper(value, total) + count + value + total + min(count, 2)
            assert compiled.execute([value]) == (expected, True)
    finally:
        compiled.stop()
    node = CompiledNode(compile_function(preserves_metadata), [int]).start()
    assert node.execute([7]) == (9, True)


def test_postponed_annotations_and_unresolved_names():
    @numba_node
    def string_annotation(value: "Signal[int]") -> "Signal[int]":  # noqa: UP037
        total: "State[int]" = 0  # noqa: UP037
        total += value
        return total + 1

    assert CompiledNode(compile_function(string_annotation), [int]).execute([2]) == (3, True)

    def annotated(value: Annotated[int, "host metadata"]):
        pass

    assert get_args(resolve_signature(annotated).parameters["value"].annotation) == (int, "host metadata")

    @numba_node
    def unresolved(value: MissingType) -> Signal[int]:  # noqa: F821
        return 0

    with pytest.raises(TypeError, match="unresolved.*MissingType"):
        compile_function(unresolved)


class CollidingOutputs:
    pass


class CollidingOutputHandler:
    def try_parse(self, return_annotation, ast_tree):
        if return_annotation is CollidingOutputs:
            return OutputAnalysis({"value": int, "total": int, "local": int})
        return None


@numba_node
def colliding_outputs(value: Signal[int]) -> CollidingOutputs:
    total: State[int] = 0
    total += value
    local = value + 10
    set_output("value", value)
    set_output("total", total)
    set_output("local", local)
    return None, None, None


def test_output_labels_can_match_inputs_state_and_locals():
    with CompilationContext():
        register_all()
        ComponentRegistry.register(SignalComponent())
        FunctionAnalyzer.register_input_handler(SignalInputHandler())
        FunctionAnalyzer.register_output_handler(CollidingOutputHandler())
        result = create_compiled_func(colliding_outputs, Signal(typ=int), extract_python_type_fn=lambda signal: signal.get_type())
    node = CompiledNode(result, [int]).start()
    assert node.execute([3]) == {"value": (3, True), "total": (3, True), "local": (13, True)}
    assert node.execute([4]) == {"value": (4, True), "total": (7, True), "local": (14, True)}


@numba_node
def tuple_numeric_call(value: Signal[int]) -> Signal[int]:
    total: State[int] = 0
    total += value
    return min((value, total)) + max(*(value, total))


def test_numeric_tuple_calls_and_callable_cache_keys(monkeypatch):
    node = CompiledNode(compile_function(tuple_numeric_call), [int]).start()
    assert node.execute([3]) == (6, True)
    assert node.execute([4]) == (11, True)
    first = compile_function(scalar_values, call_globals=globals())
    monkeypatch.setitem(globals(), "floor_value", math.ceil)
    assert compile_function(scalar_values, call_globals=globals()).semantic_key != first.semantic_key
