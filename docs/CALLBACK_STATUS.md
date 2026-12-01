# Native callback status

Every compiled callback uses ABI 2 and returns an `int32` status for each
lifecycle phase (START, EXECUTE, and STOP). `CompilationResult.callback_abi_version`
is 2. Hosts must use the matching function pointer type and check the status
before publishing outputs.

| Code | `core.errors.CallbackStatus` | Meaning                                                                        |
| ---- | ---------------------------- | ------------------------------------------------------------------------------ |
| 0    | OK                           | Callback completed successfully                                                |
| 1    | INDEX_OOB                    | Fixed-size array index outside its bounds                                      |
| 2    | INVALID_TAG                  | FFI reference tag outside its registered cases                                 |
| 3    | NULL_REF                     | Null FFI receiver                                                              |
| 4    | EXCEPTION                    | Other native exception, including assertion, missing dict key, or tuple bounds |

Errors return immediately from the failing native function and propagate through
helpers. The wrapper maps Numba's native return code to the public status; it does
not acquire the GIL, deserialize exceptions, or report through Python. Ordinary
exception paths can compile and return EXCEPTION when reached. Artifacts that
still depend on Python exception runtime symbols are rejected at compilation.
Dynamic exception constructs unsupported by Numba with NRT disabled may fail
during Numba compilation.

Both nodes and helpers use NumPy division semantics, including inf/NaN on floating
zero division.

FFI methods reject null receivers before calling C. Register a null-safe probe
with `register_ffi_method(..., allow_null=True)` (or the tagged variant) only when
the native function handles null itself. Null checks do not establish semantic
validity of non-null references and cannot detect dangling pointers.

The compiler does **not** roll back state or output writes made before an error.
A host should pass staged output storage, publish it only on OK, clear tick flags
on failure, and apply an explicit policy for partially changed state. Suppressing
ticks alone does not undo writes through live output pointers. Apply an explicit
cleanup policy for failures in START or STOP as well.

Initialize all `nrt_state_indices` and `constant_container_indices` slots to null
before START; these slots hold container pointers directly, not scalar cells.
Container cleanup skips null pointers and clears freed slots, so STOP can clean
up after partial initialization and can be called again after completed cleanup.
User STOP hooks can still fail before cleanup; this does not provide guaranteed
cleanup for arbitrary user lifecycle code.
