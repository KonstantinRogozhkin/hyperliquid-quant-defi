"""Reads the SPA's TypeScript API types: ``frontend/src/types.ts`` and every file it re-exports.

A small parser for the subset of TypeScript those files use (exported interfaces and type aliases), shared by the
contract check ``scripts/ops/check_openapi_ts_contract.py``. No TypeScript toolchain is needed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re

_COMMENT_OR_STR_RE = re.compile(
    r'("(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|`(?:\\.|[^`\\])*`)|//[^\n]*|/\*[\s\S]*?\*/'
)
_IFACE_HEADER_RE = re.compile(r"\bexport\s+interface\s+([A-Za-z_][A-Za-z0-9_]*)[^{]*\{")
_TYPE_ALIAS_RE = re.compile(r"\bexport\s+type\s+([A-Za-z_][A-Za-z0-9_]*)\s*=")
_FIELD_RE = re.compile(r'^(?:readonly\s+)?(?:"([^"]+)"|\'([^\']+)\'|([A-Za-z_$][A-Za-z0-9_$]*))\s*(\?)?\s*:')
_REEXPORT_ALL_RE = re.compile(r"^export\s+(?:type\s+)?\*\s+from\s+[\"'](\.{1,2}/[^\"']+)[\"']", re.MULTILINE)
_REEXPORT_NAMED_RE = re.compile(r"^export\s+(?:type\s+)?(?:\{[^}]*\}|\*\s+as\s+\w+)\s*from\b.*$", re.MULTILINE)


@dataclass(frozen=True)
class TsInterfaceSpec:
    name: str
    required_fields: tuple[str, ...]
    optional_fields: tuple[str, ...]
    field_types: dict[str, str] = field(default_factory=dict, compare=False)


@dataclass(frozen=True)
class TsSchemaIndex:
    interfaces: dict[str, TsInterfaceSpec]
    type_aliases: frozenset[str]


def strip_ts_comments(source: str) -> str:
    return _COMMENT_OR_STR_RE.sub(lambda m: m.group(1) if m.group(1) is not None else "", source)


def find_matching_brace(text: str, open_idx: int) -> int:
    depth, quote, escaped = 0, None, False
    for idx in range(open_idx, len(text)):
        ch = text[idx]
        if quote is not None:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == quote:
                quote = None
            continue
        if ch in ('"', "'", "`"):
            quote = ch
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return idx
    raise ValueError(f"Unclosed '{{' starting at offset {open_idx}")


def extract_fields_with_types(body: str) -> tuple[tuple[str, ...], tuple[str, ...], dict[str, str]]:
    """Top-level (required, optional) field names of a TS interface/object body and each field's type text."""
    statements: list[str] = []
    buf: list[str] = []
    brace = paren = bracket = angle = 0
    quote: str | None = None
    escaped = False
    prev = ""

    for ch in body:
        if quote is not None:
            buf.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == quote:
                quote = None
            prev = ch
            continue
        if ch in ('"', "'", "`"):
            quote = ch
            buf.append(ch)
            prev = ch
            continue
        if ch in "{([<":
            if ch == "{":
                brace += 1
            elif ch == "(":
                paren += 1
            elif ch == "[":
                bracket += 1
            else:
                angle += 1
        elif ch == "}":
            brace = max(0, brace - 1)
        elif ch == ")":
            paren = max(0, paren - 1)
        elif ch == "]":
            bracket = max(0, bracket - 1)
        elif ch == ">" and prev != "=" and angle > 0:
            angle -= 1

        if ch == ";" and brace == 0 and paren == 0 and bracket == 0 and angle == 0:
            if stmt := "".join(buf).strip():
                statements.append(stmt)
            buf.clear()
        else:
            buf.append(ch)
        prev = ch
    if tail := "".join(buf).strip():
        statements.append(tail)

    required: list[str] = []
    optional: list[str] = []
    types: dict[str, str] = {}
    for stmt in statements:
        cleaned = stmt.lstrip(",; \t\r\n")
        if not cleaned or cleaned.startswith("["):
            continue
        if (m := _FIELD_RE.match(cleaned)) is None:
            continue
        name = m.group(1) or m.group(2) or m.group(3)
        if name:
            (optional if m.group(4) == "?" else required).append(name)
            types[name] = cleaned[m.end() :].strip().rstrip(",").strip()
    return tuple(required), tuple(optional), types


def parse_ts_interfaces(ts_source: str) -> TsSchemaIndex:
    """Parse exported ``interface`` definitions and ``type`` alias names from TypeScript source."""
    stripped = strip_ts_comments(ts_source)
    interfaces: dict[str, TsInterfaceSpec] = {}
    for m in _IFACE_HEADER_RE.finditer(stripped):
        name = m.group(1)
        close_idx = find_matching_brace(stripped, m.end() - 1)
        req, opt, types = extract_fields_with_types(stripped[m.end() : close_idx])
        interfaces[name] = TsInterfaceSpec(name=name, required_fields=req, optional_fields=opt, field_types=types)
    return TsSchemaIndex(
        interfaces=interfaces,
        type_aliases=frozenset(m.group(1) for m in _TYPE_ALIAS_RE.finditer(stripped)),
    )


def load_ts_types(entry: Path) -> tuple[TsSchemaIndex, list[str]]:
    """Types exported by ``entry`` through its ``export * from "./file"`` chain, and the errors of that chain.

    The errors cover what would hide a type from the contract check: a re-export of a missing file, a form this
    parser does not follow, one name declared twice, and a file in ``types/`` that the entry never re-exports.
    """
    errors: list[str] = []
    interfaces: dict[str, TsInterfaceSpec] = {}
    aliases: set[str] = set()
    declared_in: dict[str, str] = {}
    entry = entry.resolve()
    root = entry.parent
    seen: set[Path] = set()
    queue = [entry]
    while queue:
        path = queue.pop(0)
        if path in seen:
            continue
        seen.add(path)
        name = path.relative_to(root).as_posix() if path.is_relative_to(root) else path.name
        if not path.is_file():
            errors.append(f"{name}: re-exported by the types.ts chain but the file does not exist")
            continue
        source = strip_ts_comments(path.read_text(encoding="utf-8"))
        if unsupported := _REEXPORT_NAMED_RE.findall(source):
            errors.append(f'{name}: only `export type * from "./file"` is checked, found {unsupported}')
        index = parse_ts_interfaces(source)
        for type_name in (*index.interfaces, *sorted(index.type_aliases)):
            if type_name in declared_in:
                errors.append(f"{type_name} is declared in both {declared_in[type_name]} and {name}")
            declared_in.setdefault(type_name, name)
        interfaces = {**index.interfaces, **interfaces}
        aliases |= index.type_aliases
        queue += [(path.parent / f"{target.removesuffix('.ts')}.ts").resolve() for target in _REEXPORT_ALL_RE.findall(source)]
    if orphans := sorted(p.name for p in (root / "types").glob("*.ts") if p.resolve() not in seen):
        errors.append(f"types/: files that types.ts does not re-export, so nothing checks them: {orphans}")
    return TsSchemaIndex(interfaces=interfaces, type_aliases=frozenset(aliases)), errors
