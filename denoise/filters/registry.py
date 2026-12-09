from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal, TypeVar

import numpy as np

Backend = Literal["cpu", "gpu"]
FilterCallable = TypeVar("FilterCallable", bound=Callable[..., np.ndarray])


@dataclass(frozen=True)
class IntParam:
    name: str
    label: str
    min: int = 1
    max: int = 10
    default: int = 1
    step: int = 1
    format_fn: Callable[[int], str] | None = None

    def format_value(self, value: int) -> str:
        if self.format_fn is not None:
            return self.format_fn(value)
        return str(value)


@dataclass(frozen=True)
class FloatParam:
    name: str
    label: str
    min: float = 0.1
    max: float = 5.0
    default: float = 1.0
    step: float = 0.1
    decimals: int = 2
    format_fn: Callable[[float], str] | None = None

    def format_value(self, value: float) -> str:
        if self.format_fn is not None:
            return self.format_fn(value)
        return f"{value:.{self.decimals}f}"


ParamSpec = IntParam | FloatParam


@dataclass(frozen=True)
class FilterSpec:
    id: str
    name: str
    backend: Backend
    params: tuple[ParamSpec, ...]
    func: Callable[..., np.ndarray]
    description: str = ""

    def default_kwargs(self) -> dict[str, int | float]:
        return {param.name: param.default for param in self.params}


_REGISTRY: dict[str, FilterSpec] = {}


def radius_param(max_radius: int = 10, default: int = 1) -> IntParam:
    return IntParam(
        name="k",
        label="Radius",
        min=1,
        max=max_radius,
        default=default,
        step=1,
        format_fn=lambda k: f"{k} ({2 * k + 1}×{2 * k + 1})",
    )


def register_filter(
    name: str,
    backend: Backend,
    params: Sequence[ParamSpec] = (),
    *,
    filter_id: str | None = None,
    description: str = "",
) -> Callable[[FilterCallable], FilterCallable]:
    def decorator(func: FilterCallable) -> FilterCallable:
        slug = name.lower().replace(" ", "_")
        spec_id = filter_id or f"{backend}.{slug}"
        if spec_id in _REGISTRY:
            raise ValueError(f"Duplicate filter id registered: {spec_id!r}")
        _REGISTRY[spec_id] = FilterSpec(
            id=spec_id,
            name=name,
            backend=backend,
            params=tuple(params),
            func=func,
            description=description or (func.__doc__ or "").strip(),
        )
        return func

    return decorator


def get_filters(backend: Backend | None = None) -> list[FilterSpec]:
    specs = list(_REGISTRY.values())
    if backend is not None:
        specs = [spec for spec in specs if spec.backend == backend]
    return specs


def get_filter(filter_id: str) -> FilterSpec:
    return _REGISTRY[filter_id]
