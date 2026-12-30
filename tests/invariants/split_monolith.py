"""Mechanical split of one monolithic tick function into a package (refactoring tool, not a test).

Not collected by pytest. Generalized from the one-off script that split ``hl_hip3_paper`` (#340); first used
for ``hl_stat_arb_paper``. Not supported yet: hoisting a nested closure that several units call (``hip3`` had
one, ``_close_hip3_position``) into a module function; such a function needs a ``closer`` unit plus manual
call-site edits. A *spec* module (see ``tests/invariants/split_specs/``) names the source function, cuts its body
into *units* (line ranges) and says which unit becomes which function in which module::

    .venv/bin/python -m tests.invariants.split_monolith tests/invariants/split_specs/<spec>.py

What it does, and why the result behaves exactly like the original:

* Bodies are copied verbatim (re-indented). Only names change: a local that carries a value from one unit
  to another becomes an attribute of a per-tick context (``tk.x``); a local that carries a value between the
  steps of one loop iteration becomes an attribute of a per-iteration context (``cand.x``). Which locals do
  that is decided by scope-aware analysis of every ``ast.Name`` (nested functions, lambdas and
  comprehensions shadow correctly), per unit, in execution order: a unit that binds a name unconditionally
  before any use keeps it local.
* A name that no unit rebinds after the unit that binds it is read through a local alias at the start of
  each later function (``positions = tk.positions``), so bodies stay line-for-line identical.
* ``continue`` / ``break`` of the split loop become ``return Flow.SKIP`` / ``return Flow.STOP``; each step
  returns ``Flow.NEXT`` otherwise and the driver loop runs the steps in order.
* A function with several big loops names them in ``STEP_LOOPS`` (see ``StepLoop``) instead of the single
  ``STEP_LOOP_LINE``; every loop gets its own context class and its own tuple of steps.
* ``PRECISE_LOCALS = True`` in the spec also keeps a name local when a unit binds it several times or in both
  branches of an ``if``, as long as every read follows a binding of the same unit (default off: older specs
  keep generating the same text).
* ``tk.x: T = v`` is not a valid annotated target for type checkers: the annotation moves to the field.
* Imports are resolved from the original module's imports (``ruff F821`` until fixpoint), so lazy
  function-local imports stay lazy.

Verify every split with ``carry_golden_mutate`` (old code from ``git archive`` vs new code, byte for byte).
"""

from __future__ import annotations

import ast
from collections import defaultdict
from dataclasses import dataclass
import importlib.util
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

SCOPES = (ast.FunctionDef, ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)


@dataclass
class Occ:
    name: str
    line: int
    col: int
    end_col: int
    store: bool
    unit: str
    nested: str | None  # set when the occurrence is a free variable inside a nested scope


@dataclass
class StepLoop:
    """One loop of the function whose body is cut into steps."""

    line: int  # line of the ``for`` / ``while`` header (its ``loophead`` unit)
    cand_class: str  # class of the per-iteration context
    functions: list[tuple[str]]  # step functions in execution order
    steps_name: str = "STEPS"  # module constant that holds them
    loop_vars: tuple[str, ...] = ()
    loop_var_types: tuple[str, ...] = ()
    doc: str = "Values one loop iteration carries between its steps (formerly loop-body locals)."


def _step_loops(spec: Any) -> list[StepLoop]:
    loops = getattr(spec, "STEP_LOOPS", None)
    if loops is not None:
        return [StepLoop(**loop) for loop in loops]
    if not getattr(spec, "STEP_LOOP_LINE", None):
        return []
    var = getattr(spec, "LOOP_VAR", None)
    types = (getattr(spec, "LOOP_VAR_TYPE", "Any"),) if var else ()
    return [StepLoop(spec.STEP_LOOP_LINE, spec.CAND_CLASS, spec.STEP_FUNCTIONS, loop_vars=(var,) if var else (), loop_var_types=types)]


class Splitter:
    def __init__(self, spec: Any) -> None:
        self.spec = spec
        # ``SOURCE_REF`` reads the pre-split module from git, so a re-run never reads the facade it wrote.
        ref = getattr(spec, "SOURCE_REF", None)
        self.src = (
            subprocess.run(["git", "show", f"{ref}:{spec.SOURCE}"], capture_output=True, text=True, check=True).stdout
            if ref
            else Path(spec.SOURCE).read_text(encoding="utf-8")
        )
        # Optional behaviour-preserving rewrite before the split; UNITS refer to the rewritten text.
        self.src = getattr(spec, "SOURCE_TRANSFORM", lambda s: s)(self.src)
        self.lines = self.src.splitlines()
        self.mod = ast.parse(self.src)
        self.fn = next(n for n in self.mod.body if isinstance(n, ast.FunctionDef) and n.name == spec.FUNCTION)
        self.units: list[tuple[str, int, int, str]] = list(spec.UNITS)
        self.unit_range = {u: (lo, hi) for u, lo, hi, _ in self.units}
        self.unit_kind = {u: k for u, _, _, k in self.units}
        self.order = [u for u, *_ in self.units]
        self.oidx = {u: i for i, u in enumerate(self.order)}
        self.steps = [u for u, *_, k in [(u, lo, hi, k) for u, lo, hi, k in self.units] if k == "step"]
        self.params = {a.arg for a in [*self.fn.args.args, *self.fn.args.kwonlyargs]}
        self.loops = _step_loops(spec)
        self.loop_nodes = [self._find_loop(loop.line) for loop in self.loops]
        # Which loop a step belongs to: the split loop whose body holds the step's first line.
        self.loop_of = {
            u: next(i for i, node in enumerate(self.loop_nodes) if node.lineno < self.unit_range[u][0] <= (node.end_lineno or 0))
            for u in self.steps
        }
        self.parents: dict[int, tuple[ast.AST, str]] = {}
        for node in ast.walk(self.fn):
            for fname, val in ast.iter_fields(node):
                for ch in val if isinstance(val, list) else [val]:
                    if isinstance(ch, ast.AST):
                        self.parents[id(ch)] = (node, fname)
        self.occs: list[Occ] = []
        self._collect()
        # Only the function's own locals (parameters and names it binds); module globals never move.
        local_names = self.params | {o.name for o in self.occs if o.store and o.nested is None}
        self.by_name: dict[str, list[Occ]] = defaultdict(list)
        for o in self.occs:
            if o.name in local_names:
                self.by_name[o.name].append(o)
        self.toplevel = self._toplevel_stmts()
        self.precise = bool(getattr(spec, "PRECISE_LOCALS", False))
        self._classify()
        self.jumps = self._loop_jumps()

    # ------------------------------------------------------------------ analysis

    def loop_steps(self, i: int) -> list[str]:
        return [u for u in self.steps if self.loop_of[u] == i]

    def _find_loop(self, line: int) -> ast.For | ast.While:
        return next(n for n in ast.walk(self.fn) if isinstance(n, (ast.For, ast.While)) and n.lineno == line)

    def unit_of(self, line: int) -> str:
        for name, lo, hi, _ in self.units:
            if lo <= line <= hi:
                return name
        raise KeyError(f"line {line} of {self.spec.FUNCTION} is in no unit")

    def _bound_in_scope(self, node: ast.AST) -> set[str]:
        out: set[str] = set()
        if isinstance(node, (ast.FunctionDef, ast.Lambda)):
            a = node.args
            for arg in [*a.posonlyargs, *a.args, *a.kwonlyargs, *([a.vararg] if a.vararg else []), *([a.kwarg] if a.kwarg else [])]:
                out.add(arg.arg)
            nonlocals: set[str] = set()
            for b in node.body if isinstance(node, ast.FunctionDef) else [node.body]:
                for sub in self._walk_same_scope(b):
                    if isinstance(sub, ast.Name) and isinstance(sub.ctx, (ast.Store, ast.Del)):
                        out.add(sub.id)
                    elif isinstance(sub, (ast.FunctionDef, ast.ClassDef)):
                        out.add(sub.name)
                    elif isinstance(sub, (ast.Import, ast.ImportFrom)):
                        out |= {(al.asname or al.name).split(".")[0] for al in sub.names}
                    elif isinstance(sub, ast.Nonlocal):
                        nonlocals |= set(sub.names)
                    elif isinstance(sub, ast.ExceptHandler) and sub.name:
                        out.add(sub.name)
            out -= nonlocals
        else:
            for g in node.generators:  # type: ignore[attr-defined]
                out |= {n.id for n in ast.walk(g.target) if isinstance(n, ast.Name)}
        return out

    def _walk_same_scope(self, node: ast.AST):
        yield node
        if isinstance(node, SCOPES):
            return
        for ch in ast.iter_child_nodes(node):
            yield from self._walk_same_scope(ch)

    def _collect(self) -> None:
        def add(name: str, node: ast.expr | ast.stmt, store: bool, nested: str | None, end: int | None = None) -> None:
            self.occs.append(Occ(name, node.lineno, node.col_offset, end if end is not None else node.end_col_offset or 0,
                                 store, self.unit_of(node.lineno), nested))

        def visit(node: ast.AST, shadow: frozenset[str], nested: str | None) -> None:
            if isinstance(node, SCOPES):
                inner = self._bound_in_scope(node)
                label = getattr(node, "name", None) or type(node).__name__
                inner_label = label if nested is None else nested
                if isinstance(node, ast.FunctionDef):
                    if node.name not in shadow and nested is None:
                        add(node.name, node, True, None, node.col_offset)
                    for d in [*node.decorator_list, *node.args.defaults, *[x for x in node.args.kw_defaults if x]]:
                        visit(d, shadow, nested)
                    for b in node.body:
                        visit(b, shadow | inner, inner_label)
                    return
                if isinstance(node, ast.Lambda):
                    for d in [*node.args.defaults, *[x for x in node.args.kw_defaults if x]]:
                        visit(d, shadow, nested)
                    visit(node.body, shadow | inner, inner_label)
                    return
                gens = node.generators  # type: ignore[attr-defined]
                visit(gens[0].iter, shadow, nested)
                for i, g in enumerate(gens):
                    visit(g.target, shadow | inner, inner_label)
                    if i > 0:
                        visit(g.iter, shadow | inner, inner_label)
                    for c in g.ifs:
                        visit(c, shadow | inner, inner_label)
                for part in ([node.key, node.value] if isinstance(node, ast.DictComp) else [node.elt]):  # type: ignore[attr-defined]
                    visit(part, shadow | inner, inner_label)
                return
            if isinstance(node, (ast.Import, ast.ImportFrom)) and nested is None:
                for al in node.names:
                    nm = (al.asname or al.name).split(".")[0]
                    if nm not in shadow:
                        add(nm, node, True, None, node.col_offset)
            if isinstance(node, ast.Name):
                if node.id not in shadow:
                    add(node.id, node, isinstance(node.ctx, (ast.Store, ast.Del)), nested)
                return
            for ch in ast.iter_child_nodes(node):
                visit(ch, shadow, nested)

        for b in self.fn.body:
            if isinstance(b, ast.Expr) and isinstance(b.value, ast.Constant):
                continue
            visit(b, frozenset(), None)

    def _toplevel_stmts(self) -> dict[str, list[ast.stmt]]:
        """Statements that sit directly in each unit's own block (the block its first line opens)."""
        out: dict[str, list[ast.stmt]] = defaultdict(list)
        for node in ast.walk(self.fn):
            if not isinstance(node, ast.stmt) or node is self.fn:
                continue
            try:
                u = self.unit_of(node.lineno)
            except KeyError:
                continue
            parent = self.parents.get(id(node), (None, ""))[0]
            pu = None
            if parent is not None and parent is not self.fn and isinstance(parent, ast.stmt):
                try:
                    pu = self.unit_of(parent.lineno)
                except KeyError:
                    pu = None
            if pu != u or any(parent is node_ for node_ in self.loop_nodes):
                out[u].append(node)
        return out

    def _innermost_stmt(self, line: int, col: int) -> ast.stmt:
        best = None
        for node in ast.walk(self.fn):
            if isinstance(node, ast.stmt) and node is not self.fn and node.lineno <= line <= (node.end_lineno or 0):
                starts_before = (node.lineno, node.col_offset) <= (line, col)
                ends_after = line < (node.end_lineno or 0) or col < (node.end_col_offset or 0)
                if starts_before and ends_after and (best is None or (node.lineno, node.col_offset) >= (best.lineno, best.col_offset)):
                    best = node
        assert best is not None
        return best

    @staticmethod
    def _contains(node: ast.AST, o: Occ) -> bool:
        if isinstance(node, (ast.FunctionDef, ast.Import, ast.ImportFrom)) and node.lineno == o.line and node.col_offset == o.col:
            return True
        return any(isinstance(n, ast.Name) and n.lineno == o.line and n.col_offset == o.col for n in ast.walk(node))

    def first_store_safe(self, name: str, uo: list[Occ]) -> bool:
        """The unit's first occurrence binds ``name`` unconditionally and every other use follows it."""
        occs = sorted(uo, key=lambda o: (o.line, o.col))
        first, rest = occs[0], occs[1:]
        if not first.store or first.nested is not None:
            return False
        st = self._innermost_stmt(first.line, first.col)
        parent, fname = self.parents[id(st)]
        block = getattr(parent, fname)
        if not isinstance(block, list):
            return False
        later = block[block.index(st) + 1:]
        if isinstance(st, (ast.Assign, ast.AnnAssign)):
            targets = st.targets if isinstance(st, ast.Assign) else [st.target]
            if not any(self._contains(t, first) for t in targets):
                return False
            if st.value is not None and any(isinstance(n, ast.Name) and n.id == name for n in ast.walk(st.value)):
                return False
            return all(any(self._contains(b, o) for b in later) or any(self._contains(t, o) for t in targets) for o in rest)
        if isinstance(st, (ast.For, ast.AsyncFor)):
            if not self._contains(st.target, first) or any(isinstance(n, ast.Name) and n.id == name for n in ast.walk(st.iter)):
                return False
            return all(any(self._contains(b, o) for b in st.body) or self._contains(st.target, o) for o in rest)
        if isinstance(st, (ast.Import, ast.ImportFrom, ast.FunctionDef)):
            return st.lineno == first.line and st.col_offset == first.col and all(any(self._contains(b, o) for b in later) for o in rest)
        return False

    def must_def_top(self, u: str, name: str, uo: list[Occ]) -> bool:
        if not self.first_store_safe(name, uo):
            return False
        first = sorted(uo, key=lambda o: (o.line, o.col))[0]
        st = self._innermost_stmt(first.line, first.col)
        return any(st is x for x in self.toplevel[u])

    def _must_bind(self, st: ast.AST, name: str) -> bool:
        """The statement binds ``name`` on every path that goes on to the next statement."""
        if isinstance(st, ast.Assign) or (isinstance(st, ast.AnnAssign) and st.value is not None):
            targets = st.targets if isinstance(st, ast.Assign) else [st.target]
            return any(isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store) and n.id == name for tg in targets for n in ast.walk(tg))
        if isinstance(st, ast.If):
            jumps = (ast.Continue, ast.Break, ast.Return, ast.Raise)
            return all(b and (isinstance(b[-1], jumps) or any(self._must_bind(x, name) for x in b)) for b in (st.body, st.orelse))
        return False

    def _bound_before(self, name: str, o: Occ) -> bool:
        """A binding made in the same unit always runs before this read."""
        lo = self.unit_range[o.unit][0]
        node: ast.AST = self._innermost_stmt(o.line, o.col)
        while node is not self.fn:
            parent, fname = self.parents[id(node)]
            block = getattr(parent, fname)
            if isinstance(block, list):
                at = next(i for i, x in enumerate(block) if x is node)
                if any(isinstance(x, ast.stmt) and x.lineno >= lo and self._must_bind(x, name) for x in block[:at]):
                    return True
            if isinstance(parent, ast.For) and fname == "body" and parent.lineno >= lo:
                if any(isinstance(n, ast.Name) and n.id == name for n in ast.walk(parent.target)):
                    return True
            node = parent
        return False

    def bound_in_unit(self, name: str, uo: list[Occ]) -> bool:
        """First-store analysis, or (``PRECISE_LOCALS``) a binding of the unit before each of its reads."""
        if self.first_store_safe(name, uo):
            return True
        reads = [o for o in uo if not o.store or isinstance(self._innermost_stmt(o.line, o.col), ast.AugAssign)]
        return self.precise and all(self._bound_before(name, o) for o in reads)

    def defines(self, u: str, name: str, uo: list[Occ]) -> bool:
        """After the step ``u`` the name is always bound by it."""
        if self.must_def_top(u, name, uo):
            return True
        return self.precise and self.bound_in_unit(name, uo) and any(self._must_bind(st, name) for st in self.toplevel[u])

    def _classify(self) -> None:
        verbatim = {u for u, *_, k in self.units if k in ("prologue", "epilogue")}
        closer_units = {u for u, *_, k in self.units if k == "closer"}
        groups: dict[str, set[str]] = {}
        shared: dict[str, list[set[str]]] = {}
        for name, os_ in self.by_name.items():
            if name in getattr(self.spec, "CLOSERS", {}):
                continue
            units: dict[str, list[Occ]] = defaultdict(list)
            for o in os_:
                units[o.unit].append(o)
            group: set[str] = set()
            if any(o.unit in closer_units and o.nested is not None for o in os_):
                group |= set(units)
            binders = {u for u, uo in units.items() if any(o.store for o in uo)}
            if name in self.params:
                binders.add(self.order[0])
            in_loops: list[set[str]] = []  # what each use inside a step needs to share
            for u, uo in units.items():
                if u in self.loop_of and name in self.loops[self.loop_of[u]].loop_vars:
                    if any(o.store for o in uo):
                        raise SystemExit(f"step {u} rebinds the loop variable {name!r}")
                    continue  # every step gets the loop variables as arguments
                if u in verbatim:
                    if self.unit_kind[u] == "epilogue":
                        group |= {u} | binders
                    continue
                if self.bound_in_unit(name, uo):
                    continue
                if u in self.steps:
                    steps = self.loop_steps(self.loop_of[u])
                    k = steps.index(u)
                    definer = next((d for d in reversed(steps[:k]) if d in units and self.defines(d, name, units[d])), None)
                    if definer is not None:
                        in_loops.append({s for s in steps[steps.index(definer): k + 1] if s in units})
                    else:
                        in_loops.append({u} | {b for b in binders if self.oidx[b] < self.oidx[u] or b in steps})
                    group |= in_loops[-1]
                else:
                    group |= {u} | {b for b in binders if self.oidx[b] < self.oidx[u] or u in closer_units}
            if group & closer_units:
                group |= binders
            if len(group) == 1 and not (group & closer_units):
                continue
            if group:
                groups[name] = group
                shared[name] = in_loops
        self.groups = groups
        # Per-iteration: only steps use the name, and no use reaches from one loop into another.
        loop_sets = [set(self.loop_steps(i)) for i in range(len(self.loops))]
        self.cand = {
            n for n, g in groups.items() if g <= set(self.steps) and all(any(s <= ls for ls in loop_sets) for s in shared[n])
        }
        self.tick = set(groups) - self.cand
        first = self.order[0]
        prologue_bound = {n for n in self.tick if n in self.params or any(o.store and self.unit_kind[o.unit] == "prologue" for o in self.by_name[n])}
        self.frozen: set[str] = set()
        for n in self.tick:
            outside = [o for o in self.by_name[n] if o.store and self.unit_kind[o.unit] != "prologue" and o.unit in groups[n]]
            if n in prologue_bound and not outside:
                self.frozen.add(n)
                continue
            st = [o for o in self.by_name[n] if o.store and o.unit in groups[n]]
            if len(st) == 1 and st[0].nested is None and n not in prologue_bound and self.unit_kind[st[0].unit] != "closer":
                u = st[0].unit
                if self.must_def_top(u, n, [o for o in self.by_name[n] if o.unit == u]):
                    self.frozen.add(n)
        self.prologue_bound = prologue_bound
        self.mutable = self.tick - self.frozen
        del first
        self.flagged = [n for n in self.cand for i in range(len(self.loops)) if self._carried_over(n, i)]
        if self.flagged:
            raise SystemExit(f"loop-carried per-iteration names (need a manual decision): {sorted(self.flagged)}")
        for bad in ("tk", "cand", "flow", "Flow", "step"):
            if bad in self.by_name:
                raise SystemExit(f"the function already uses the name {bad!r}")

    def _carried_over(self, n: str, i: int) -> bool:
        """The first use of ``n`` in loop ``i`` reads it: the value comes from the previous iteration."""
        steps = set(self.loop_steps(i))
        occs = sorted((o for o in self.by_name[n] if o.unit in steps and o.unit in self.groups[n]), key=lambda o: (o.line, o.col))
        return bool(occs) and not occs[0].store

    def cand_names(self, i: int) -> list[str]:
        """Fields of the per-iteration context of loop ``i``."""
        return sorted(n for n in self.cand if self.groups[n] & set(self.loop_steps(i)))

    def _loop_jumps(self) -> dict[tuple[int, int], str]:
        out: dict[tuple[int, int], str] = {}

        def visit(node: ast.AST, owner: ast.AST | None, loop: ast.AST) -> None:
            if isinstance(node, (ast.FunctionDef, ast.Lambda)):
                return
            if isinstance(node, (ast.Continue, ast.Break)) and owner is loop:
                out[(node.lineno, node.col_offset)] = "return Flow.SKIP" if isinstance(node, ast.Continue) else "return Flow.STOP"
            for fname, val in ast.iter_fields(node):
                for ch in val if isinstance(val, list) else [val]:
                    if isinstance(ch, ast.AST):
                        visit(ch, node if isinstance(node, (ast.For, ast.While)) and fname in ("body", "orelse") else owner, loop)

        for loop in self.loop_nodes:
            for st in loop.body:
                visit(st, loop, loop)
        return out

    # ------------------------------------------------------------------ rewriting

    def store_units(self, n: str) -> set[str]:
        out = set()
        for o in self.by_name[n]:
            if o.store:
                if self.unit_kind[o.unit] == "closer":
                    out |= set(self.spec.CLOSERS_CALLED_FROM.get(o.unit, ()))
                else:
                    out.add(o.unit)
        return out

    def settled_before(self, n: str, units: list[str]) -> bool:
        first = min(self.oidx[u] for u in units)
        su = self.store_units(n)
        if su & set(units):
            return False
        if any(su & set(self.loop_steps(self.loop_of[u])) for u in units if u in self.loop_of):
            return False
        return all(self.oidx[u] < first for u in su)

    def frozen_bind(self, n: str) -> tuple[str, ast.stmt] | None:
        st = [o for o in self.by_name[n] if o.store and o.unit in self.groups[n] and self.unit_kind[o.unit] not in ("prologue", "epilogue")]
        if not st:
            return None
        return st[0].unit, self._innermost_stmt(st[0].line, st[0].col)

    def annotations(self) -> dict[str, str]:
        params = {
            a.arg: ast.get_source_segment(self.src, a.annotation) or "Any"
            for a in [*self.fn.args.args, *self.fn.args.kwonlyargs]
            if a.annotation is not None
        }
        return params | {
            node.target.id: ast.get_source_segment(self.src, node.annotation) or "Any"
            for node in ast.walk(self.fn)
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
        }

    def rewrite(self, units: list[str]) -> tuple[list[str], set[str]]:
        """Dedented body lines of ``units`` and the names to alias from ``tk`` at the function start."""
        unit_set = set(units)
        edits: dict[int, list[tuple[int, int, str]]] = defaultdict(list)
        alias: set[str] = set()
        after: dict[int, list[str]] = defaultdict(list)
        bound_here: set[str] = set()
        for o in self.occs:
            if o.unit not in unit_set:
                continue
            n = o.name
            g = self.groups.get(n)
            if g is None or o.unit not in g:
                continue
            if n in self.cand and o.store and o.col == o.end_col:
                # A nested ``def`` used by a later step: define it here, hand it over on the context. It reads
                # the per-iteration values through ``cand``, so it keeps seeing their current state.
                st = self._innermost_stmt(o.line, o.col)
                assert isinstance(st, ast.FunctionDef), f"line {o.line}: cannot hand over {n}"
                after[st.end_lineno or st.lineno].append(" " * st.col_offset + f"cand.{n} = {n}")
            elif n in self.cand:
                edits[o.line].append((o.col, o.end_col, f"cand.{n}"))
            elif n in self.mutable and self.settled_before(n, units):
                alias.add(n)
            elif n in self.mutable:
                edits[o.line].append((o.col, o.end_col, f"tk.{n}"))
            elif n in self.frozen:
                fb = self.frozen_bind(n)
                if fb is not None and fb[0] in unit_set:
                    bound_here.add(n)
                else:
                    alias.add(n)
        for n in bound_here:
            _, st = self.frozen_bind(n)  # type: ignore[misc]
            ind = len(self.lines[st.lineno - 1]) - len(self.lines[st.lineno - 1].lstrip())
            after[st.end_lineno or st.lineno].append(" " * ind + f"tk.{n} = {n}")
        for node in ast.walk(self.fn):
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
                ln, col = node.target.lineno, node.target.col_offset
                if any(e[0] == col and e[2].endswith("." + node.target.id) for e in edits.get(ln, [])):
                    assert node.annotation.end_lineno == ln
                    edits[ln].append((node.target.end_col_offset or 0, node.annotation.end_col_offset or 0, ""))
        lines = sorted({n for u in units for n in range(self.unit_range[u][0], self.unit_range[u][1] + 1)})
        for (ln, col), repl in self.jumps.items():
            if ln in lines:
                word = "continue" if repl.endswith("SKIP") else "break"
                assert self.lines[ln - 1][col:col + len(word)] == word
                edits[ln].append((col, col + len(word), repl))
        out: list[str] = []
        for ln in lines:
            text = self.lines[ln - 1]
            for c0, c1, repl in sorted(edits.get(ln, []), reverse=True):
                text = text[:c0] + repl + text[c1:]
            out.append(text)
            out.extend(after.get(ln, []))
        nonblank = [x for x in out if x.strip() and not x.lstrip().startswith("#")]
        base = min(len(x) - len(x.lstrip()) for x in nonblank) if nonblank else 0
        ded = [("" if not x.strip() else x[base:]) for x in out]
        for x in out:
            assert not x.strip() or x[:base].strip() == "", (x, base)
        while ded and not ded[0]:
            ded.pop(0)
        while ded and not ded[-1]:
            ded.pop()
        return ded, alias


# ---------------------------------------------------------------------- assembly


def _indent(lines: list[str], n: int) -> list[str]:
    return [(" " * n + x) if x else "" for x in lines]


def _orig_imports(mod: ast.Module) -> dict[str, str]:
    out: dict[str, str] = {}
    for node in mod.body:
        if isinstance(node, ast.ImportFrom) and node.module:
            for al in node.names:
                renamed = f" as {al.asname}" if al.asname and al.asname != al.name else ""
                out[al.asname or al.name] = f"from {node.module} import {al.name}{renamed}"
        elif isinstance(node, ast.Import):
            for al in node.names:
                out[(al.asname or al.name).split(".")[0]] = f"import {al.name}" + (f" as {al.asname}" if al.asname else "")
    return out


STD_IMPORTS = {
    "Any": "from typing import Any",
    "Callable": "from collections.abc import Callable",
    "Enum": "from enum import Enum",
    "dataclass": "from dataclasses import dataclass",
    "field": "from dataclasses import field",
    "Path": "from pathlib import Path",
}


def build(spec: Any) -> None:
    sp = Splitter(spec)
    pkg_dir = Path("src") / spec.PACKAGE.replace(".", "/")
    pkg_dir.mkdir(parents=True, exist_ok=True)
    tk_cls = spec.TICK_CLASS
    sig_t = f"tk: {tk_cls}"

    def step_sig(loop: StepLoop) -> str:
        # A ``while`` loop has no loop variable: its steps only take the two contexts.
        return ", ".join([sig_t, f"cand: {loop.cand_class}", *(f"{v}: {ty}" for v, ty in zip(loop.loop_vars, loop.loop_var_types, strict=True))])

    def func(name: str, units: list[str], doc: str, kind: str, ret: str) -> list[str]:
        body, alias = sp.rewrite(units)
        sig = step_sig(sp.loops[sp.loop_of[units[0]]]) if kind == "step" else sig_t
        return [f"def {name}({sig}) -> {ret}:", f'    """{doc}"""', *[f"    {n} = tk.{n}" for n in sorted(alias)],
                *_indent(body, 4), *(["    return Flow.NEXT"] if kind == "step" else [])]

    def driver(name: str, units: list[str], doc: str, header_unit: str) -> list[str]:
        body, alias = sp.rewrite([*units, header_unit])
        header = body[-1]
        body = body[:-1]
        while body and not body[-1]:
            body.pop()
        loop = next(x for x in sp.loops if x.line == sp.unit_range[header_unit][0])
        steps = ", ".join(f for f, *_ in loop.functions)
        step_args = ", ".join(["tk", "cand", *loop.loop_vars])
        return [f"def {name}(tk: {tk_cls}) -> None:", f'    """{doc}"""', *[f"    {n} = tk.{n}" for n in sorted(alias)],
                *_indent(body, 4), *([""] if body or alias else []), "    " + header, f"        cand = {loop.cand_class}()", "        flow = Flow.NEXT",
                f"        for step in {loop.steps_name}:", f"            flow = step({step_args})", "            if flow is not Flow.NEXT:",
                "                break", "        if flow is Flow.STOP:", "            break", "", "",
                "# Former body of the loop, in order; each step returns ``Flow``.", f"{loop.steps_name} = ({steps},)"]

    ann = sp.annotations()
    types = dict(getattr(spec, "FIELD_TYPES", {}))
    req = sorted(n for n in sp.tick if n in sp.prologue_bound)
    later = sorted(sp.tick - set(req))

    def later_type(n: str) -> str:
        if n in getattr(spec, "LIST_FIELDS", {}):
            return f"{spec.LIST_FIELDS[n]} = field(default_factory=list)"
        a = ann.get(n)
        return f"{a} = None" if a and ("None" in a or a == "Any") else "Any = None"

    context = [
        "class Flow(Enum):",
        '    """Outcome of one loop step: go on, skip the item (``continue``) or end the loop (``break``)."""',
        "", '    NEXT = "next"', '    SKIP = "skip"', '    STOP = "stop"', "", "",
        "@dataclass(slots=True)", f"class {tk_cls}:",
        f'    """Variables shared by the phases of one tick (formerly locals of ``{spec.FUNCTION}``).', "",
        "    The first group is set before the phases run; the rest is bound by the phase that",
        '    computes it (``None`` until then)."""', "",
        *[f"    {n}: {types.get(n, ann.get(n, 'Any'))}" for n in req], "",
        *[f"    {n}: {later_type(n)}" for n in later],
    ]
    for i, loop in enumerate(sp.loops):
        context += ["", "", "@dataclass(slots=True)", f"class {loop.cand_class}:", f'    """{loop.doc}"""', "",
                    *[f"    {n}: {later_type(n)}" for n in sp.cand_names(i)]]
    modules: dict[str, dict[str, Any]] = {"context": {"doc": spec.CONTEXT_DOC, "parts": [context], "defines": ["Flow", tk_cls, *(x.cand_class for x in sp.loops)]}}
    for mname, doc, names in spec.HELPERS:
        parts = []
        for nm in names:
            node = next(n for n in sp.mod.body if (getattr(n, "name", None) == nm) or (
                isinstance(n, (ast.Assign, ast.AnnAssign)) and any(isinstance(t, ast.Name) and t.id == nm for t in (n.targets if isinstance(n, ast.Assign) else [n.target]))))
            lo = node.lineno - len(getattr(node, "decorator_list", []))
            while lo > 1 and sp.lines[lo - 2].startswith("#"):
                lo -= 1
            parts.append(sp.lines[lo - 1:node.end_lineno])
        modules.setdefault(mname, {"doc": doc, "parts": [], "defines": []})
        modules[mname]["parts"] += parts
        modules[mname]["defines"] += list(names)
    for mname, doc, fname, units, fdoc, kind, ret in spec.FUNCTIONS:
        modules.setdefault(mname, {"doc": doc, "parts": [], "defines": []})
        if kind == "driver":
            part = driver(fname, units[:-1], fdoc, units[-1])
            modules[mname]["defines"] += [fname, next(x.steps_name for x in sp.loops if x.line == sp.unit_range[units[-1]][0])]
        else:
            part = func(fname, units, fdoc, kind, ret)
            modules[mname]["defines"].append(fname)
        modules[mname]["parts"].append(part)

    # tick module: signature + prologue verbatim + context construction + driver text + epilogue verbatim
    sig_lo, sig_hi = spec.SIGNATURE_LINES
    tick_lines = [*getattr(spec, "TICK_PREAMBLE", []), *[spec.SIGNATURE_REWRITE(x) for x in sp.lines[sig_lo - 1:sig_hi]]]
    for _u, lo, hi, k in sp.units:
        if k == "prologue":
            tick_lines += sp.lines[lo - 1:hi]
    ind = " " * spec.DRIVER_INDENT
    tick_lines += ["", f"{ind}tk = {tk_cls}(", *[f"{ind}    {n}={n}," for n in req], f"{ind})"]
    tick_lines += [ind + x if x else "" for x in spec.DRIVER_LINES]
    for _u, lo, hi, k in sp.units:
        if k == "epilogue":
            tick_lines += sp.lines[lo - 1:hi]
    tick_lines += spec.AFTER_EPILOGUE
    modules.setdefault(spec.TICK_MODULE, {"doc": spec.TICK_DOC, "parts": [], "defines": []})
    modules[spec.TICK_MODULE]["parts"].append(tick_lines)
    modules[spec.TICK_MODULE]["defines"].append(spec.FUNCTION)

    defined_in = {d: m for m, v in modules.items() for d in v["defines"]}
    pool = {**_orig_imports(sp.mod), **STD_IMPORTS, **getattr(spec, "IMPORT_OVERRIDES", {})}

    def render(mname: str, imports: list[str]) -> str:
        m = modules[mname]
        body: list[str] = []
        for p in m["parts"]:
            body += (["", ""] if body else []) + list(p)
        merged: dict[str, list[str]] = {}
        plain: list[str] = []
        for imp in set(imports):
            if imp.startswith("from ") and " as " not in imp:
                mod_name, _, nm = imp[5:].partition(" import ")
                merged.setdefault(mod_name, []).append(nm)
            else:
                plain.append(imp)
        imps = plain + [f"from {k} import {', '.join(sorted(set(v), key=str.lower))}" for k, v in merged.items()]
        imps = [i if len(i) <= 120 else i.replace(" import ", " import (\n    ", 1).replace(", ", ",\n    ") + ",\n)" for i in imps]
        std = sorted((i for i in imps if "hl_quant" not in i and not i.split()[1].startswith(("httpx", "numpy", "pandas"))), key=lambda x: x.split()[1].lower())
        third = sorted((i for i in imps if i.split()[1].startswith(("httpx", "numpy", "pandas"))), key=lambda x: x.split()[1].lower())
        own = sorted((i for i in imps if "hl_quant" in i), key=lambda x: x.split()[1].lower())
        head = [f'"""{m["doc"]}"""', "", "from __future__ import annotations", ""]
        for block in (std, third, own):
            if block:
                head += block + [""]
        if m.get("logger"):
            head += ["logger = logging.getLogger(__name__)", ""]
        text = "\n".join([*head, "", *body]).rstrip() + "\n"
        for old, new in getattr(spec, "TEXT_REPLACEMENTS", {}).items():
            text = text.replace(old, new)
        return text

    def undefined(path: Path) -> set[str]:
        res = subprocess.run([".venv/bin/ruff", "check", "--select", "F821", "--output-format", "concise", str(path)], capture_output=True, text=True)
        return set(re.findall(r"Undefined name `([^`]+)`", res.stdout))

    (pkg_dir / "__init__.py").write_text(f'"""{spec.PACKAGE_DOC}"""\n', encoding="utf-8")
    imports: dict[str, list[str]] = {m: [] for m in modules}
    for _ in range(5):
        changed = False
        for mname in modules:
            path = pkg_dir / f"{mname}.py"
            path.write_text(render(mname, imports[mname]), encoding="utf-8")
            for nm in sorted(undefined(path)):
                if nm == "logger" and "logging" in pool:  # every module logs under its own name
                    modules[mname]["logger"] = True
                    imp = pool["logging"]
                elif nm in defined_in and defined_in[nm] != mname:
                    imp = f"from {spec.PACKAGE}.{defined_in[nm]} import {nm}"
                elif nm in pool:
                    imp = pool[nm]
                else:
                    print(f"!! {mname}: unresolved name {nm}")
                    continue
                if imp not in imports[mname]:
                    imports[mname].append(imp)
                    changed = True
        if not changed:
            break
    for mname in modules:
        (pkg_dir / f"{mname}.py").write_text(render(mname, imports[mname]), encoding="utf-8")

    print("tick (mutable):", sorted(sp.mutable))
    print("tick (frozen):", sorted(sp.frozen))
    print("per-iteration:", sorted(sp.cand))
    if getattr(spec, "PARTIAL", False):  # one function leaves a module that keeps other code: edit it by hand
        return

    # facade: every former top-level name, re-exported from where it now lives
    facade_names = []
    for n in sp.mod.body:
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            facade_names.append(n.name)
        elif isinstance(n, (ast.Assign, ast.AnnAssign)):
            for t in n.targets if isinstance(n, ast.Assign) else [n.target]:
                if isinstance(t, ast.Name):
                    facade_names.append(t.id)
    missing = [n for n in facade_names if n not in defined_in]
    if missing:
        raise SystemExit(f"top-level names not assigned to a module: {missing}")
    doc = ast.get_docstring(sp.mod, clean=False) or ""
    facade = ['"""' + doc.rstrip() + "\n\n" + spec.FACADE_NOTE.rstrip() + '\n"""', "", "from __future__ import annotations", "",
              *getattr(spec, "FACADE_EXTRA", [])]
    for n in sorted(facade_names, key=lambda x: (defined_in[x], x)):
        facade.append(f"from {spec.PACKAGE}.{defined_in[n]} import {n} as {n}")
    Path(spec.SOURCE).write_text("\n".join(facade) + "\n", encoding="utf-8")


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    path = Path(sys.argv[1])
    loader = importlib.util.spec_from_file_location("split_spec", path)
    assert loader is not None and loader.loader is not None
    spec = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(spec)
    build(spec)


if __name__ == "__main__":
    main()
