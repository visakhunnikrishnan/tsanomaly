"""Cross-version compatibility helpers."""

from __future__ import annotations

import dataclasses
import sys
from typing import Any


def dataclass(*args: Any, **kwargs: Any) -> Any:
    """``dataclasses.dataclass`` that ignores ``slots`` before Python 3.10."""
    if sys.version_info < (3, 10):
        kwargs.pop("slots", None)
    return dataclasses.dataclass(*args, **kwargs)
