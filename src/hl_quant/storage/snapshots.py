"""Disk persistence for the pure ``domain`` registries (ADR-003: ``domain`` does no I/O).

:class:`~hl_quant.domain.instruments.InstrumentRegistry` and
:class:`~hl_quant.domain.factors.FactorStore` serialize to plain dicts
(``to_snapshot_dict`` / ``from_snapshot_dict``); this module writes those dicts atomically and
reads them back. A missing file or a non-mapping document loads as an empty registry.
"""

from __future__ import annotations

from collections.abc import Mapping
import json
from pathlib import Path
from typing import Any, Protocol

from hl_quant.common.io import write_json_atomic
from hl_quant.domain.factors import FactorStore
from hl_quant.domain.instruments import InstrumentRegistry

__all__ = [
    "load_factor_store",
    "load_instrument_registry",
    "save_factor_store",
    "save_instrument_registry",
]


class _SnapshotSerializable(Protocol):
    def to_snapshot_dict(self) -> dict[str, Any]: ...


def _save(obj: _SnapshotSerializable, path: Path) -> None:
    write_json_atomic(Path(path), obj.to_snapshot_dict())


def _load_mapping(path: Path) -> Mapping[str, Any] | None:
    p = Path(path)
    if not p.is_file():
        return None
    raw = json.loads(p.read_text(encoding="utf-8"))
    return raw if isinstance(raw, Mapping) else None


def save_instrument_registry(registry: InstrumentRegistry, path: Path) -> None:
    """Atomically write ``registry.to_snapshot_dict()`` to ``path``."""
    _save(registry, path)


def load_instrument_registry(path: Path) -> InstrumentRegistry:
    """Load a registry written by :func:`save_instrument_registry` (empty if missing or malformed)."""
    doc = _load_mapping(path)
    return InstrumentRegistry() if doc is None else InstrumentRegistry.from_snapshot_dict(doc)


def save_factor_store(store: FactorStore, path: Path) -> None:
    """Atomically write ``store.to_snapshot_dict()`` to ``path``."""
    _save(store, path)


def load_factor_store(path: Path) -> FactorStore:
    """Load a factor store written by :func:`save_factor_store` (empty if missing or malformed)."""
    doc = _load_mapping(path)
    return FactorStore() if doc is None else FactorStore.from_snapshot_dict(doc)
