"""Cross-version compatibility helpers."""

from __future__ import annotations

import dataclasses
import sys
from typing import Any

if sys.version_info >= (3, 11):
    from typing import dataclass_transform
else:
    from typing_extensions import dataclass_transform


@dataclass_transform(field_specifiers=(dataclasses.field,))
def dataclass(*args: Any, **kwargs: Any) -> Any:
    """``dataclasses.dataclass`` that ignores ``slots`` before Python 3.10."""
    if sys.version_info < (3, 10):
        kwargs.pop("slots", None)
    return dataclasses.dataclass(*args, **kwargs)
