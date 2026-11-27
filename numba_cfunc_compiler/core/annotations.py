"""Resolve postponed annotations while preserving host-specific typing metadata."""

import inspect
from types import SimpleNamespace
from typing import get_type_hints


def resolve_signature(func, signature=None, *, globalns=None, localns=None):
    signature = signature if signature is not None else inspect.signature(func)
    namespace = dict(getattr(func, "__globals__", {}))
    namespace.update(globalns or {})
    local = dict(localns or {})
    if inspect.isfunction(func):
        local.update((name, cell.cell_contents) for name, cell in zip(func.__code__.co_freevars, func.__closure__ or ()))
    annotations = {name: param.annotation for name, param in signature.parameters.items() if param.annotation is not inspect.Parameter.empty}
    if signature.return_annotation is not inspect.Signature.empty:
        annotations["return"] = signature.return_annotation
    try:
        resolved = get_type_hints(SimpleNamespace(__annotations__=annotations), globalns=namespace, localns=local, include_extras=True)
    except (NameError, TypeError) as exc:
        name = getattr(func, "__qualname__", getattr(func, "name", "callback"))
        raise TypeError(f"Unable to resolve annotations for '{name}': {exc}") from exc
    return signature.replace(
        parameters=[param.replace(annotation=resolved.get(name, param.annotation)) for name, param in signature.parameters.items()],
        return_annotation=resolved.get("return", signature.return_annotation),
    )
