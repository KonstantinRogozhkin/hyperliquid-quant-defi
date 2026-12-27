"""Structural distance between strategy sources: does this file implement an idea we already tried?

A reference metric for grouping trials, **not a gate**: one template on other coins is a structural clone that can
still trade differently. Return and position overlap is what the promoted pool prunes on.

The source is only parsed, never executed. Two sources are compared by the weighted Jaccard overlap of all canonical
subtrees of ``generate_weights``. The idea is the originality measure of ``lucawuerker/alpha-factor-agents``
(arXiv:2612.25399), changed where it misread our models:

* A local name stands for the expression it was computed from. Numbering the names instead makes one extra line at the
  top renumber everything below it; dropping them makes two signals in the same portfolio code look alike.
* Helper functions count only through their calls, so a shared ``_project_weights`` is not a shared idea, but a
  changed helper still shows wherever it is used.
* Numbers become ``INT`` / ``FLOAT``: another window is the same structure. Another coin differs only where it is
  written, not in everything computed from it.
* Operands of ``+`` and ``*`` are sorted; imports, docstrings, annotations and ``STRATEGY_MODE`` are dropped.
"""

from __future__ import annotations

import ast
from collections.abc import Mapping
from functools import lru_cache
import hashlib
import math

__all__ = ["TEMPLATE_DISTANCE", "ast_complexity", "ast_distance", "cluster_families", "family_id"]

# Below this two sources are one template. Active registry models on 2026-12-26: the two pairs of clones sit at 0.04
# and 0.14, the next pair (another signal in the same portfolio code) at 0.31.
TEMPLATE_DISTANCE = 0.25
ENTRYPOINT = "generate_weights"

_LABEL_NODES = (ast.operator, ast.unaryop, ast.boolop, ast.cmpop)
_DROPPED_FIELDS = frozenset({"ctx", "type_comment", "annotation", "returns", "decorator_list", "type_params", "kind"})

# Fingerprint of a canonical subtree -> (how often it occurs, its node count).
Profile = Mapping[str, tuple[int, int]]


def _is_dropped(stmt: ast.stmt) -> bool:
    if isinstance(stmt, (ast.Import, ast.ImportFrom, ast.Pass)):
        return True
    if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
        return True  # docstring or a bare literal
    if isinstance(stmt, ast.AnnAssign) and stmt.value is None:
        return True
    return isinstance(stmt, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "STRATEGY_MODE" for t in stmt.targets)


def _is_entrypoint(stmt: ast.stmt) -> bool:
    return isinstance(stmt, ast.FunctionDef) and stmt.name == ENTRYPOINT


def _strategy_body(source: str) -> list[ast.stmt] | None:
    """Module statements that carry the computation, ``None`` when this is not a readable strategy source."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return None
    if not any(_is_entrypoint(stmt) for stmt in tree.body):
        return None
    return [stmt for stmt in tree.body if not _is_dropped(stmt)]


class _Walker:
    """Fingerprints every subtree while following what each local name was computed from."""

    def __init__(self, helpers: dict[str, ast.stmt]) -> None:
        self.counts: dict[str, tuple[int, int]] = {}
        self._helpers = helpers  # module functions nobody has referred to yet
        self._globals: dict[str, str] = {}
        self._origin = self._globals  # origins visible in the scope being read

    def visit(self, node: ast.AST) -> tuple[str, str, int]:
        """Count ``node`` and its subtrees; return ``(digest, origin, size)``.

        ``origin`` is the digest without string literals. It is what a name assigned from ``node`` stands for, so the
        same template on another coin keeps the same origins and differs only where the coin is written.
        """
        if isinstance(node, ast.Constant):
            value = node.value
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return self._add([type(value).__name__.upper()], [])
            return self._add([repr(value)], [], origin="STR" if isinstance(value, str) else None)
        if isinstance(node, ast.Name):
            return self._add(["Name", self._origin_of(node.id)], [])
        if isinstance(node, (ast.FunctionDef, ast.Lambda)):
            return self._function(node)

        kind = type(node).__name__
        label, children = ["Assign" if kind == "AnnAssign" else kind], []
        # The value is read before the target is bound, the iterable before the loop variable and body.
        for name in sorted(node._fields, key=lambda f: f not in {"value", "iter", "generators"}):
            if name in _DROPPED_FIELDS or name == "simple":
                continue
            field = getattr(node, name, None)
            for item in field if isinstance(field, list) else [field]:
                if isinstance(item, _LABEL_NODES):
                    label.append(type(item).__name__)
                elif isinstance(item, ast.stmt) and _is_dropped(item):
                    continue
                elif isinstance(item, ast.AST):
                    if name in {"target", "targets"} and children:
                        self._bind(item, repr((label, children[0][1])), mutates=isinstance(node, ast.AugAssign))
                    children.append(self.visit(item))
                elif item is not None:
                    label.append(str(item))
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)) and _is_all_strings(node.elts):
            return self._add(label, children, origin="STRS")  # a basket of four coins or of five is one template
        commutative = isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Mult))
        return self._add(label, children, commutative=commutative)

    def _origin_of(self, name: str) -> str:
        if name in self._origin:
            return self._origin[name]
        if name in self._helpers:
            # Read the helper at its first use, wherever the file defines it. Its own subtrees are not counted.
            # It is no longer pending while it is read, so a recursive helper ends up as its plain name.
            helper = self._helpers.pop(name)
            counts, scope = self.counts, self._origin
            self.counts, self._origin = {}, self._globals
            self._globals[name] = self.visit(helper)[1]
            self.counts, self._origin = counts, scope
        return self._globals.get(name, name)

    def _function(self, node: ast.FunctionDef | ast.Lambda) -> tuple[str, str, int]:
        outer, self._origin = self._origin, dict(self._origin)
        args = node.args
        for i, arg in enumerate([*args.posonlyargs, *args.args, *args.kwonlyargs]):
            self._origin[arg.arg] = f"arg{i}"
        children = [self.visit(d) for d in [*args.defaults, *args.kw_defaults] if d is not None]
        if isinstance(node, ast.Lambda):
            children.append(self.visit(node.body))
        else:
            children += [self.visit(stmt) for stmt in node.body if not _is_dropped(stmt)]
        self._origin = outer
        result = self._add([type(node).__name__], children)
        if isinstance(node, ast.FunctionDef):
            self._origin[node.name] = result[1]
        return result

    def _bind(self, target: ast.AST, origin: str, *, mutates: bool) -> None:
        if isinstance(target, (ast.Tuple, ast.List)):
            for i, item in enumerate(target.elts):
                self._bind(item, f"{origin}[{i}]", mutates=mutates)
            return
        while isinstance(target, (ast.Subscript, ast.Attribute, ast.Starred)):
            mutates = mutates or not isinstance(target, ast.Starred)
            target = target.value
        if isinstance(target, ast.Name):
            before = self._origin.get(target.id, "") if mutates else ""
            self._origin[target.id] = _digest((before, origin))

    def _add(
        self, label: list[str], children: list[tuple[str, str, int]], *, origin: str | None = None, commutative: bool = False
    ) -> tuple[str, str, int]:
        digests, origins = [c[0] for c in children], [c[1] for c in children]
        if commutative:
            digests.sort()
            origins.sort()
        digest, size = _digest((label, digests)), 1 + sum(c[2] for c in children)
        self.counts[digest] = (self.counts.get(digest, (0, 0))[0] + 1, size)
        return digest, _digest((label, origins)) if origin is None else origin, size


def _is_all_strings(items: list[ast.expr]) -> bool:
    return bool(items) and all(isinstance(i, ast.Constant) and isinstance(i.value, str) for i in items)


def _digest(payload: object) -> str:
    return hashlib.blake2b(repr(payload).encode("utf-8"), digest_size=12).hexdigest()


@lru_cache(maxsize=4096)
def _profile(source: str) -> Profile | None:
    body = _strategy_body(source)
    if body is None:
        return None
    definitions: dict[str, ast.stmt] = {stmt.name: stmt for stmt in body if isinstance(stmt, (ast.FunctionDef, ast.ClassDef))}
    entrypoint = definitions.pop(ENTRYPOINT)
    walker = _Walker(definitions)
    try:
        # Module constants and helpers only give their names an origin; a change in one shows wherever it is used.
        for stmt in body:
            if not isinstance(stmt, (ast.FunctionDef, ast.ClassDef)):
                walker.visit(stmt)
        walker.counts.clear()
        walker.visit(entrypoint)
    except RecursionError:
        return None
    return walker.counts


@lru_cache(maxsize=4096)
def _weight(source: str) -> float:
    return sum(count * (1.0 + math.log1p(size)) for count, size in (_profile(source) or {}).values())


def ast_distance(source_a: str, source_b: str) -> float | None:
    """``0.0`` for the same computation, ``1.0`` for nothing in common, ``None`` when either cannot be measured."""
    a, b = _profile(source_a), _profile(source_b)
    if a is None or b is None:
        return None
    shared, total = [], []
    for key in a.keys() | b.keys():
        (count_a, size_a), (count_b, size_b) = a.get(key, (0, 0)), b.get(key, (0, 0))
        weight = 1.0 + math.log1p(max(size_a, size_b))
        shared.append(weight * min(count_a, count_b))
        total.append(weight * max(count_a, count_b))
    return 1.0 - math.fsum(shared) / math.fsum(total)  # exact sums: the result does not depend on the set order


def ast_complexity(source: str) -> int | None:
    """Operators, calls, comparisons and numeric constants: how many things could have been tuned."""
    body = _strategy_body(source)
    if body is None:
        return None
    n = 0
    for stmt in body:
        for node in ast.walk(stmt):
            if isinstance(node, (ast.BinOp, ast.UnaryOp, ast.Call)):
                n += 1
            elif isinstance(node, ast.BoolOp):
                n += len(node.values) - 1
            elif isinstance(node, ast.Compare):
                n += len(node.ops)
            elif isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
                n += 1
    return n


def family_id(source: str) -> str:
    """Id of the template family founded by ``source``."""
    return "fam_" + hashlib.sha256(source.encode("utf-8")).hexdigest()[:12]


def cluster_families(sources: Mapping[str, str], *, threshold: float = TEMPLATE_DISTANCE) -> dict[str, str]:
    """``name -> family id``: sources linked by a chain of distances below ``threshold`` form one family.

    The first member in the mapping's order founds the family. Unmeasurable sources are left out.
    """
    names = [n for n, src in sources.items() if _profile(src) is not None]
    founder = {n: n for n in names}

    def root(name: str) -> str:
        while founder[name] != name:
            name = founder[name]
        return name

    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            ra, rb = root(a), root(b)
            light, heavy = sorted((_weight(sources[a]), _weight(sources[b])))
            if ra == rb or 1.0 - light / heavy >= threshold:  # the sizes alone already put them further apart
                continue
            d = ast_distance(sources[a], sources[b])
            if d is not None and d < threshold:
                first, second = sorted((ra, rb), key=names.index)
                founder[second] = first
    return {n: family_id(sources[root(n)]) for n in names}
