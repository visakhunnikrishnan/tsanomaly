"""Plugin registry.

Every pipeline stage is looked up by (kind, name). ``requires`` gates on
importability and raises a clear error naming the extra at *instantiation*,
not import.
"""

from __future__ import annotations

import importlib.util
from typing import Any, Callable, TypeVar

from tsanomaly.core.errors import ConfigError, MissingExtraError

T = TypeVar("T")

KINDS = (
    "preprocessor",
    "season_detector",
    "baseline_model",
    "calibrator",
    "episode_detector",
    "scorer_component",
    "relator",
    "event_model",
    "narrator",
    "store",
)

_REGISTRY: dict[tuple[str, str], tuple[type, str | None]] = {}


def register(kind: str, name: str, requires: str | None = None) -> Callable[[type[T]], type[T]]:
    if kind not in KINDS:
        raise ConfigError(f"unknown registry kind {kind!r}; valid: {KINDS}")

    def deco(cls: type[T]) -> type[T]:
        key = (kind, name)
        if key in _REGISTRY:
            raise ConfigError(f"duplicate registration for {key}")
        _REGISTRY[key] = (cls, requires)
        return cls

    return deco


def get(kind: str, name: str) -> type:
    """Return the registered class, enforcing its optional-dependency gate."""
    key = (kind, name)
    if key not in _REGISTRY:
        raise ConfigError(f"no plugin registered for {key}")
    cls, requires = _REGISTRY[key]
    if requires is not None and importlib.util.find_spec(requires) is None:
        raise MissingExtraError(name, requires)
    return cls


def create(kind: str, name: str, *args: Any, **kwargs: Any) -> Any:
    return get(kind, name)(*args, **kwargs)


def names(kind: str) -> list[str]:
    return sorted(n for (k, n) in _REGISTRY if k == kind)


def load_plugins() -> int:
    """Import third-party plugins advertised under the ``tsanomaly.plugins``
    entry-point group; importing a plugin module runs its ``@register``
    decorators. Returns the number of plugins loaded."""
    from importlib.metadata import entry_points

    count = 0
    for ep in entry_points(group="tsanomaly.plugins"):
        ep.load()
        count += 1
    return count
