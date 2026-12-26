"""Optional integrations with agent frameworks."""

from importlib import import_module
from types import ModuleType


def _require_extra(module: str, extra: str) -> ModuleType:
    try:
        return import_module(module)
    except ImportError as exc:
        raise _extra_import_error(extra) from exc


def _extra_import_error(extra: str) -> ImportError:
    return ImportError(
        f"This integration requires the {extra!r} extra. Install it with "
        f'`pip install "agent-memory[{extra}]"`.'
    )
