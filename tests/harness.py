"""
Standalone harness for numba_cfunc_compiler tests.

Compiles @numba_node functions and exposes the raw C function pointer
for use by the C test runner.

Usage:
    from tests.harness import Signal, compile_function, numba_node
    from numba_cfunc_compiler.api import State

    @numba_node
    def add(x: Signal[int], y: Signal[int]) -> Signal[int]:
        return x + y

    result = compile_function(add)
    func_ptr = result.compiled_func.address   # raw C function pointer (int)

The compiled function has the C signature:
    int32_t (*)(void** outputs, int8_t* output_ticked,
             void** state, int8_t lifecycle_phase,
             void** inputs, int8_t* input_ticked, int8_t* input_valid)
"""

import ctypes
import inspect
from enum import Enum, auto
from typing import Any, Generic, TypeVar, get_args, get_origin

from numba import types

from numba_cfunc_compiler.core.analysis import FunctionAnalyzer, InputTypeHandler, OutputAnalysis, OutputTypeHandler, ParameterInfo
from numba_cfunc_compiler.core.annotations import resolve_signature
from numba_cfunc_compiler.core.compile import CompilationResult, create_compiled_func
from numba_cfunc_compiler.core.context import CompilationContext
from numba_cfunc_compiler.core.defaults import register_all
from numba_cfunc_compiler.extension.callback_components import (
    CallbackComponent,
    CfuncParam,
    ComponentInputs,
    ComponentRegistry,
    MaterializationPhase,
)
from numba_cfunc_compiler.extension.input_sources import SourceField, register_input_source

__all__ = [
    "CompiledNode",
    "Signal",
    "compile_function",
    "numba_node",
    "setup_standalone_context",
]


T = TypeVar("T")

_DEFAULT_VALUES = {int: 0, float: 0.0, bool: False}


class Signal(Generic[T]):
    """Minimal signal type for standalone use. Wraps a typed value."""

    def __init__(self, value: Any = None, typ: type | None = None):
        self._type = typ or (type(value) if value is not None else int)
        self._value = value if value is not None else _DEFAULT_VALUES.get(self._type, 0)

    def get_type(self) -> type:
        return self._type


class HarnessInputCategory(Enum):
    SIGNAL = auto()


class SignalInputHandler(InputTypeHandler):
    def try_parse(self, param: inspect.Parameter, ann: Any) -> ParameterInfo | None:
        if get_origin(ann) is not Signal:
            return None
        args = get_args(ann)
        if not args:
            return None
        return ParameterInfo(expected_type=args[0], category=HarnessInputCategory.SIGNAL)

    def validate_value(self, param_name: str, value: Any, expected_type: Any) -> Any:
        if not isinstance(value, Signal):
            raise TypeError(f"Expected Signal, got {type(value)}")
        return value


class SingleSignalOutputHandler(OutputTypeHandler):
    def try_parse(self, return_annotation: Any, ast_tree) -> OutputAnalysis | None:
        if get_origin(return_annotation) is not Signal:
            return None
        args = get_args(return_annotation)
        if not args:
            return None
        return OutputAnalysis(outputs={None: args[0]})


def numba_node(f):
    """No-op decorator for standalone use."""
    return f


# Array names for standalone harness
_INPUTS_ARRAY_NAME = "inputs"
_TICKED_ARRAY_NAME = "input_ticked"
_VALID_ARRAY_NAME = "input_valid"

ACTIVE_SOURCE = register_input_source(
    identity=("tests", "signal.active"),
    fields=(
        SourceField("valid", types.CPointer(types.int8)),
        SourceField("ticked", types.CPointer(types.int8)),
        SourceField("index", types.intp),
    ),
)
PASSIVE_SOURCE = register_input_source(
    identity=("tests", "signal.passive"),
    fields=(SourceField("valid", types.CPointer(types.int8)), SourceField("index", types.intp)),
)


@ACTIVE_SOURCE.method("valid")
def active_valid(signal):
    return signal.source.valid[signal.source.index] != 0


@ACTIVE_SOURCE.method("ticked")
def active_ticked(signal):
    return signal.source.ticked[signal.source.index] != 0


@PASSIVE_SOURCE.method("valid")
def passive_valid(signal):
    return signal.source.valid[signal.source.index] != 0


class SignalComponent(CallbackComponent):
    """Signal inputs for standalone harness (inputs, input_ticked, input_valid)."""

    id = "harness.signal"
    order = 0  # mimic a normal user extension appended after built-in categories
    materialization_phase = MaterializationPhase.EXECUTE

    @property
    def cfunc_params(self):
        return [
            CfuncParam("inputs", "CPointer(voidptr)"),
            CfuncParam("input_ticked", "CPointer(int8)"),
            CfuncParam("input_valid", "CPointer(int8)"),
        ]

    def create_variables(self, inputs: ComponentInputs, factory):
        from numba_cfunc_compiler.core.variable_access import SourceAccess
        from numba_cfunc_compiler.types.factory import HostTypeFactory

        ordered_input_signals = []

        for input_idx, (name, signal_obj) in enumerate(inputs.input_analysis.get_by_category(HarnessInputCategory.SIGNAL).items()):
            var_type = HostTypeFactory.resolve(inputs.extract_python_type_fn(signal_obj))
            var = SourceAccess(
                array_idx=input_idx,
                type=var_type,
                name=name,
                storage_location=_INPUTS_ARRAY_NAME,
                source=ACTIVE_SOURCE,
                metadata={"valid": _VALID_ARRAY_NAME, "ticked": _TICKED_ARRAY_NAME, "index": input_idx},
            )
            factory.add_variable(var, component=self.id)
            ordered_input_signals.append(signal_obj)
        return {"ordered_input_signals": ordered_input_signals}


_standalone_ctx: CompilationContext | None = None


def setup_standalone_context() -> CompilationContext:
    """Return the shared standalone CompilationContext (created once)."""
    global _standalone_ctx
    if _standalone_ctx is None:
        ctx = CompilationContext()
        with ctx:
            register_all()
            ComponentRegistry.register(SignalComponent())
            FunctionAnalyzer.register_input_handler(SignalInputHandler())
            FunctionAnalyzer.register_output_handler(SingleSignalOutputHandler())
        _standalone_ctx = ctx
    return _standalone_ctx


def compile_function(func, *, call_globals=None, start_body=None, stop_body=None, options=None, **constants) -> CompilationResult:
    """Compile a @numba_node function and return the result.

    Args:
        func: A function decorated with @numba_node.
        **constants: Values for constant (non-Signal) parameters, baked in at compile time.

    Returns:
        CompilationResult with:
          .compiled_func          - Numba cfunc object
          .compiled_func.address  - raw C function pointer (int)
          .state_values           - initial state values
          .outputs                - ordered mapping from output name (or None) to Python type

    Example:
        @numba_node
        def scale(x: Signal[int], factor: int) -> Signal[int]:
            return x * factor

        result = compile_function(scale, factor=3)
        func_ptr = result.compiled_func.address
        # Pass func_ptr to C++ runtime
    """
    sig = resolve_signature(func, localns=call_globals)
    compile_args = []

    for pname, param in sig.parameters.items():
        ann = param.annotation
        if hasattr(ann, "__origin__") and ann.__origin__ is Signal:
            inner_type = get_args(ann)[0]
            compile_args.append(Signal(typ=inner_type))
        else:
            if pname in constants:
                compile_args.append(constants[pname])
            elif param.default is not inspect.Parameter.empty:
                compile_args.append(param.default)
            else:
                raise TypeError(f"Constant parameter '{pname}' has no default value. Provide it as: compile_function(func, {pname}=value)")

    ctx = setup_standalone_context()
    with ctx:
        return create_compiled_func(
            func,
            *compile_args,
            extract_python_type_fn=lambda s: s.get_type(),
            decorator_name="@numba_node",
            call_globals=call_globals,
            start_body=start_body,
            stop_body=stop_body,
            options=options,
        )


# ---------------------------------------------------------------------------
# Cross-platform execution driver
#
# Mirrors the ABI set up by cfunc_caller.c, but in pure Python + ctypes so it
# runs on every platform (Windows included) without needing a C compiler.
# This is what actually *executes* compiled cfuncs so runtime/FFI bugs (symbol
# export, ABI/type-width mismatches in the dict/list runtime) surface here.
#
# cfunc signature (see cfunc_caller.c):
#   int32_t (*)(void** outputs, int8_t* output_ticked,
#            void** state, int8_t lifecycle_phase,
#            void** inputs, int8_t* input_ticked, int8_t* input_valid)
# ---------------------------------------------------------------------------

LIFECYCLE_EXECUTE = 0
LIFECYCLE_START = 1
LIFECYCLE_STOP = 2

CFUNC_T = ctypes.CFUNCTYPE(
    ctypes.c_int32,  # CallbackStatus
    ctypes.POINTER(ctypes.c_void_p),  # outputs
    ctypes.POINTER(ctypes.c_int8),  # output_ticked
    ctypes.POINTER(ctypes.c_void_p),  # state
    ctypes.c_int8,  # lifecycle_phase
    ctypes.POINTER(ctypes.c_void_p),  # inputs
    ctypes.POINTER(ctypes.c_int8),  # input_ticked
    ctypes.POINTER(ctypes.c_int8),  # input_valid
)


def _slot_arrays(n):
    """Return (int64 storage array, void* array) where ptr[i] points at &storage[i].

    Each cfunc value slot is an 8-byte cell; the void* array is what the cfunc
    receives, matching cfunc_caller.c's `inputs[i] = &input_storage[i]` layout.
    """
    count = max(n, 1)
    storage = (ctypes.c_int64 * count)()
    ptrs = (ctypes.c_void_p * count)()
    base = ctypes.addressof(storage)
    for i in range(count):
        ptrs[i] = base + i * ctypes.sizeof(ctypes.c_int64)
    return storage, ptrs


class CompiledNode:
    """Drive a compiled ``@numba_node`` cfunc from Python via ctypes.

    Example::

        result = compile_function(dict_contains)
        node = CompiledNode(result, input_types=[int]).start()
        val, ticked = node.execute([1])

    ``input_types`` are the plain Python types (``int``/``float``/``bool``) of
    the Signal inputs, in declaration order. Output types are taken from the
    compilation result.
    """

    def __init__(self, result, input_types):
        self._func = CFUNC_T(result.compiled_func.address)
        self._input_types = list(input_types)
        self._n_inputs = len(self._input_types)

        self._output_names = None if None in result.outputs else list(result.outputs)
        self._output_types = list(result.outputs.values())
        self._n_outputs = len(self._output_types)

        # ``state_values`` is only present when the node declares state.
        self._n_state = len(getattr(result, "state_values", ()) or ())

        self._in_store, self._inputs = _slot_arrays(self._n_inputs)
        self._out_store, self._outputs = _slot_arrays(self._n_outputs)
        self._struct_outputs = {}
        for idx, output_type in enumerate(self._output_types):
            if isinstance(output_type, type) and issubclass(output_type, ctypes.Structure):
                value = output_type()
                self._struct_outputs[idx] = value
                self._outputs[idx] = ctypes.addressof(value)
        # State cells start zeroed (NULL); container state is allocated on START.
        self._state_store, self._state = _slot_arrays(self._n_state)
        self._raw_state_buffers = []
        for idx, size in zip(getattr(result, "struct_state_indices", ()), getattr(result, "struct_state_sizes", ())):
            raw = (ctypes.c_uint8 * size)()
            self._raw_state_buffers.append(raw)
            self._state[idx] = ctypes.addressof(raw)

        n_in = max(self._n_inputs, 1)
        self._in_ticked = (ctypes.c_int8 * n_in)(*([1] * n_in))
        self._in_valid = (ctypes.c_int8 * n_in)(*([1] * n_in))
        self._out_ticked = (ctypes.c_int8 * max(self._n_outputs, 1))()

    @staticmethod
    def _write(store, idx, py_type, value):
        if py_type is float:
            ctypes.c_double.from_buffer(store, idx * ctypes.sizeof(ctypes.c_int64)).value = float(value)
        else:  # int / bool live in the low bytes of the int64 cell
            store[idx] = int(value)

    def _read(self, store, idx, py_type):
        if idx in self._struct_outputs:
            value = py_type()
            ctypes.memmove(ctypes.addressof(value), ctypes.addressof(self._struct_outputs[idx]), ctypes.sizeof(py_type))
            return value
        if py_type is float:
            return ctypes.c_double.from_buffer(store, idx * ctypes.sizeof(ctypes.c_int64)).value
        if py_type is bool:
            return bool(store[idx] & 0xFF)
        return int(store[idx])

    def _call(self, phase):
        self.status = self._func(
            self._outputs,
            self._out_ticked,
            self._state,
            ctypes.c_int8(phase),
            self._inputs,
            self._in_ticked,
            self._in_valid,
        )
        assert self.status == 0, f"Callback failed in phase {phase}: status {self.status}"

    def start(self):
        """Run the START lifecycle phase (allocates container state). Returns self."""
        self._call(LIFECYCLE_START)
        return self

    def stop(self):
        """Run the STOP lifecycle phase."""
        self._call(LIFECYCLE_STOP)

    def execute(self, values, ticked=None, valid=None):
        """Run one EXECUTE tick with the given input values; return outputs.

        Returns ``(value, ticked)`` for a single-output node.
        """
        for i, value in enumerate(values):
            self._write(self._in_store, i, self._input_types[i], value)
            self._in_ticked[i] = 1 if ticked is None else int(ticked[i])
            self._in_valid[i] = 1 if valid is None else int(valid[i])
        for i in range(self._n_outputs):
            self._out_ticked[i] = 0

        self._call(LIFECYCLE_EXECUTE)

        values_out = [self._read(self._out_store, i, self._output_types[i]) for i in range(self._n_outputs)]
        ticks_out = [bool(self._out_ticked[i]) for i in range(self._n_outputs)]
        if self._output_names is not None:
            return {name: (values_out[i], ticks_out[i]) for i, name in enumerate(self._output_names)}
        if self._n_outputs == 1:
            return values_out[0], ticks_out[0]
        return list(zip(values_out, ticks_out))
