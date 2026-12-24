"""Dataset formats and the dataset catalogue: the one way a network is loaded.

Two extension points, so a new dataset or a new kind of dataset never needs
a change in the environment, the trainer or the service:

* A **format** turns a path into canonical ``(NetworkTables, NetworkMeta)``.
  ``canonical`` (CSV folder, zip or xlsx) and ``opendss`` are built in. A new
  kind of data (pandapower JSON, MATPOWER, a utility export, ...) is one
  ``register_format(name, detect, load)`` call.
* A **catalogue entry** names a dataset: path, format, role and schema
  version. A new network is one entry in ``configs/datasets.yaml`` (or one
  ``catalog.register(...)`` call for an upload).

Roles keep the evaluation honest. ``train`` networks form the curriculum
pool, ``heldout`` networks are never trained on (the transfer axis of the
frozen suite), ``validation`` networks are loaded for checks only.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import yaml

from dnr.schema.contract import SCHEMA_V1, SCHEMA_VERSIONS, V_BAND
from dnr.schema import validate as V

ROOT = Path(__file__).resolve().parents[2]
CATALOG_PATH = ROOT / "configs" / "datasets.yaml"
ROLES = ("train", "heldout", "validation")


# ---------------------------------------------------------------- formats

@dataclass(frozen=True)
class Format:
    name: str
    detect: Callable[[Path], bool]          # cheap: does this path look like mine?
    load: Callable[..., tuple]              # (path, schema_version) -> (tables, meta)


FORMATS: dict[str, Format] = {}


def register_format(name: str, detect: Callable[[Path], bool],
                    load: Callable[..., tuple]) -> None:
    """Add a data format. Later registrations replace earlier ones by name."""
    FORMATS[name] = Format(name, detect, load)


def _detect_canonical(p: Path) -> bool:
    if p.is_file():
        return p.suffix.lower() in (".xlsx", ".zip")
    return p.is_dir() and (any(p.glob("*.xlsx")) or (p / "bus.csv").exists()
                           or (p / "branch.csv").exists())


def _load_canonical(path: Path, schema_version: str = SCHEMA_V1):
    from dnr.io.csv_canonical import validate_and_load
    return validate_and_load(path, schema_version)


def _detect_opendss(p: Path) -> bool:
    if p.is_file():
        return p.suffix.lower() == ".dss"
    return p.is_dir() and any(p.glob("*.dss")) and not (p / "bus.csv").exists()


def _load_opendss(path: Path, schema_version: str = SCHEMA_V1):
    from dnr.io.dss_io import load_dss
    return load_dss(path, schema_version)


register_format("canonical", _detect_canonical, _load_canonical)
register_format("opendss", _detect_opendss, _load_opendss)


def detect_format(path: str | Path) -> str:
    p = Path(path)
    hits = [f.name for f in FORMATS.values() if f.detect(p)]
    if not hits:
        raise V.ValidationError(
            f"no registered format recognises {p} (known: {sorted(FORMATS)})")
    if len(hits) > 1:
        raise V.ValidationError(
            f"{p} matches several formats {hits}; name one explicitly")
    return hits[0]


def load_network(path: str | Path, fmt: str | None = None,
                 schema_version: str = SCHEMA_V1):
    """Path (or upload) -> canonical (tables, meta), whatever the format."""
    if schema_version not in SCHEMA_VERSIONS:
        raise V.ValidationError(f"unknown schema_version: {schema_version}")
    fmt = fmt or detect_format(path)
    if fmt not in FORMATS:
        raise V.ValidationError(f"unknown format {fmt!r} (known: {sorted(FORMATS)})")
    return FORMATS[fmt].load(Path(path), schema_version)


# ---------------------------------------------------------------- catalogue

@dataclass
class DatasetEntry:
    name: str
    path: str                                # relative to the repo root, or absolute
    format: str = "auto"
    role: str = "train"
    schema_version: str = SCHEMA_V1
    enabled: bool = True
    notes: str = ""

    def resolved_path(self) -> Path:
        p = Path(self.path)
        return p if p.is_absolute() else ROOT / p


class DatasetCatalog:
    def __init__(self, entries: list[DatasetEntry] | None = None):
        self._entries: dict[str, DatasetEntry] = {}
        for e in entries or []:
            self.register_entry(e)

    @classmethod
    def from_yaml(cls, path: str | Path = CATALOG_PATH) -> "DatasetCatalog":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        entries = []
        for name, spec in (raw.get("datasets") or {}).items():
            unknown = set(spec) - set(DatasetEntry.__dataclass_fields__) - {"name"}
            if unknown:
                raise V.ValidationError(
                    f"dataset {name!r}: unknown keys {sorted(unknown)}")
            entries.append(DatasetEntry(name=name, **spec))
        return cls(entries)

    def register_entry(self, e: DatasetEntry) -> None:
        if e.role not in ROLES:
            raise V.ValidationError(f"dataset {e.name!r}: role {e.role!r} not in {ROLES}")
        if e.schema_version not in SCHEMA_VERSIONS:
            raise V.ValidationError(
                f"dataset {e.name!r}: unknown schema_version {e.schema_version!r}")
        if e.format != "auto" and e.format not in FORMATS:
            raise V.ValidationError(
                f"dataset {e.name!r}: unknown format {e.format!r} "
                f"(known: {sorted(FORMATS)})")
        self._entries[e.name] = e

    def register(self, name: str, path: str | Path, **kw) -> DatasetEntry:
        e = DatasetEntry(name=name, path=str(path), **kw)
        self.register_entry(e)
        return e

    def names(self, role: str | None = None) -> list[str]:
        return [n for n, e in self._entries.items()
                if e.enabled and (role is None or e.role == role)]

    def entry(self, name: str) -> DatasetEntry:
        if name not in self._entries:
            raise V.ValidationError(
                f"unknown dataset {name!r} (catalogue: {sorted(self._entries)})")
        e = self._entries[name]
        if not e.enabled:
            raise V.ValidationError(f"dataset {name!r} is disabled: {e.notes}")
        return e

    def load(self, name: str):
        e = self.entry(name)
        fmt = None if e.format == "auto" else e.format
        return load_network(e.resolved_path(), fmt, e.schema_version)

    def graph(self, name: str, band: tuple | None = None):
        """Catalogue name -> GraphData, with the run's voltage band applied."""
        from dnr.schema.graph import build_graph_data
        tables, meta = self.load(name)
        if band is not None:
            meta.v_band = tuple(band)
        return build_graph_data(tables, meta)


_catalog: DatasetCatalog | None = None


def get_catalog() -> DatasetCatalog:
    """The process-wide catalogue (configs/datasets.yaml)."""
    global _catalog
    if _catalog is None:
        _catalog = (DatasetCatalog.from_yaml() if CATALOG_PATH.exists()
                    else DatasetCatalog())
    return _catalog


def reset_catalog() -> None:
    global _catalog
    _catalog = None
