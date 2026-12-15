# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""A fake or a callback adds to a shared count only through ``Tally``.

The package can call a test's fakes and callbacks (a model stub, a transport,
a patched method, a mock's ``side_effect``) from its worker threads. A
``collections.Counter`` that two of them change can lose a count, and an exact
count then fails at random: a required CI check failed so
(``test_optional_gleaning``: ``Counter({'gleaning': 2, 'graph': 1})``).

The rule, for each module under ``tests/``: a change of a ``Counter``
(``c[k] op= v``, ``c[k] = v``, ``del c[k]``, ``c.update(...)``,
``c.subtract(...)``) is an error when

1. it is in a ``def`` or a ``lambda`` (an ``async def``, with each function
   in it, is left out: a coroutine runs on one event loop);
2. it is not in a ``with`` block whose context manager's name holds "lock";
3. the ``Counter`` outlives one call of that function: a name bound to
   ``Counter(...)`` in an enclosing function (a closure) or in the module, an
   attribute ``self.x`` that the class or a base class of the module binds to
   ``Counter(...)``, or, in a nested function, such an attribute of another
   object.

The rule does not see threads: it also reports such a ``Counter`` that one
thread changes. Count with :class:`tests.fixtures.tally.Tally` (or under a
lock). The rule is a tripwire for these forms, not coverage
(docs/decisions/0003): a counter spelled another way (a ``dict``, a
``defaultdict``, an ``int``) passes it.
"""

from __future__ import annotations

import ast
import textwrap
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

TESTS = Path(__file__).resolve().parents[1]
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)
_Function = ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda


def _is_counter(value: ast.expr | None) -> bool:
    """``Counter(...)``, ``Counter[T](...)`` or ``collections.Counter(...)``."""
    if not isinstance(value, ast.Call):
        return False
    func = value.func.value if isinstance(value.func, ast.Subscript) else value.func
    if isinstance(func, ast.Name):
        return func.id == "Counter"
    return (
        isinstance(func, ast.Attribute)
        and func.attr == "Counter"
        and isinstance(func.value, ast.Name)
        and func.value.id == "collections"
    )


def _bindings(node: ast.AST) -> list[tuple[list[ast.expr], ast.expr | None]]:
    if isinstance(node, ast.Assign):
        return [(node.targets, node.value)]
    if isinstance(node, ast.AnnAssign):
        return [([node.target], node.value)]
    return []


def _own_nodes(scope: ast.AST) -> list[ast.AST]:
    """The nodes of a scope, without those of the functions and classes in it."""
    found, todo = [], list(ast.iter_child_nodes(scope))
    while todo:
        node = todo.pop()
        found.append(node)
        if not isinstance(node, (*_FUNCTIONS, ast.ClassDef)):
            todo.extend(ast.iter_child_nodes(node))
    return found


def _locals(function: _Function) -> set[str]:
    arguments = function.args
    names = {
        a.arg for a in (*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs)
    }
    names |= {a.arg for a in (arguments.vararg, arguments.kwarg) if a is not None}
    declared: set[str] = set()
    for node in _own_nodes(function):
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            declared |= set(node.names)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
    return names - declared


def _counter_names(scope: ast.AST) -> set[str]:
    return {
        target.id
        for node in _own_nodes(scope)
        for targets, value in _bindings(node)
        if _is_counter(value)
        for target in targets
        if isinstance(target, ast.Name)
    }


def _counter_attributes(cls: ast.ClassDef) -> set[str]:
    return {
        target.attr
        for node in ast.walk(cls)
        for targets, value in _bindings(node)
        if _is_counter(value)
        for target in targets
        if isinstance(target, ast.Attribute)
        and isinstance(target.value, ast.Name)
        and target.value.id == "self"
    }


def _changed(node: ast.AST) -> ast.expr | None:
    """The expression whose ``Counter`` the statement changes, if it changes one."""
    if isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Subscript):
        return node.target.value
    if isinstance(node, (ast.Assign, ast.Delete)):
        for target in node.targets:
            if isinstance(target, ast.Subscript):
                return target.value
    call = node.value if isinstance(node, ast.Expr) else node
    if (
        isinstance(call, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and call.func.attr in {"update", "subtract"}
    ):
        return call.func.value
    return None


def _holds_lock(node: ast.With) -> bool:
    for item in node.items:
        manager = item.context_expr
        name = (
            manager.attr
            if isinstance(manager, ast.Attribute)
            else manager.id if isinstance(manager, ast.Name) else ""
        )
        if "lock" in name.lower():
            return True
    return False


def unshared_changes(source: str, filename: str = "<test>") -> list[tuple[int, str]]:
    """``(line, statement)`` for each change of a shared ``Counter`` the rule
    above reports."""
    tree = ast.parse(source, filename)
    in_module = _counter_names(tree)
    classes = {c.name: c for c in ast.walk(tree) if isinstance(c, ast.ClassDef)}

    def attributes(cls: ast.ClassDef, seen: frozenset[str] = frozenset()) -> set[str]:
        found = _counter_attributes(cls)
        for base in cls.bases:
            if (
                isinstance(base, ast.Name)
                and base.id in classes
                and base.id not in seen
            ):
                found |= attributes(classes[base.id], seen | {cls.name})
        return found

    anywhere = set().union(*(_counter_attributes(c) for c in classes.values()))
    found: list[tuple[int, str]] = []

    def shared(
        target: ast.expr, functions: list[_Function], owner: ast.ClassDef | None
    ) -> bool:
        if isinstance(target, ast.Name):
            if target.id in _locals(functions[-1]):
                return False
            for outer in reversed(functions[:-1]):
                if target.id in _locals(outer):
                    return target.id in _counter_names(outer)
            return target.id in in_module
        if not isinstance(target, ast.Attribute):
            return False
        if isinstance(target.value, ast.Name) and target.value.id == "self" and owner:
            return target.attr in attributes(owner)
        return len(functions) > 1 and target.attr in anywhere

    def report(
        node: ast.stmt | ast.expr,
        functions: list[_Function],
        owner: ast.ClassDef | None,
    ) -> None:
        target = _changed(node)
        if target is not None and shared(target, functions, owner):
            found.append((node.lineno, ast.unparse(node).splitlines()[0]))

    def visit(
        node: ast.AST,
        functions: list[_Function],
        owner: ast.ClassDef | None,
        locked: bool,
    ) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                visit(child, functions, child, locked)
            elif isinstance(child, ast.AsyncFunctionDef):
                continue
            elif isinstance(child, _FUNCTIONS):
                if isinstance(child, ast.Lambda):
                    report(child.body, [*functions, child], owner)
                visit(child, [*functions, child], owner, False)
            elif isinstance(child, ast.With):
                visit(child, functions, owner, locked or _holds_lock(child))
            else:
                if functions and not locked and isinstance(child, ast.stmt):
                    report(child, functions, owner)
                visit(child, functions, owner, locked)

    visit(tree, [], None, False)
    return found


def test_no_fake_or_callback_changes_a_shared_counter() -> None:
    modules = sorted(TESTS.rglob("*.py"))
    # The tree is found (a moved tests/ would make the check pass on nothing).
    assert len(modules) > 300 and TESTS / "fixtures" / "tally.py" in modules
    sources = {path: path.read_text(encoding="utf-8") for path in modules}
    found = [
        f"{path.relative_to(TESTS.parent)}:{line}: {text}"
        for path, source in sources.items()
        if "Counter" in source  # the rule needs a Counter(...) binding
        for line, text in unshared_changes(source, str(path))
    ]
    assert not found, "count with tests.fixtures.tally.Tally.add:\n" + "\n".join(found)


_REPORTED = {
    "a closure's increment": """
        def setup():
            calls = Counter()
            def transport(request):
                calls[request] += 1
            return transport
    """,
    "a closure's assignment, deletion and update": """
        def setup():
            seen = collections.Counter()
            def hook(key):
                seen[key] = 1
                del seen[key]
                seen.update([key])
                seen.subtract([key])
            return hook
    """,
    "a lambda": """
        def setup():
            seen = Counter[str]()
            return lambda key: seen.update([key])
    """,
    "a fake's method": """
        class Model:
            def __init__(self):
                self.calls: Counter[str] = Counter()
            def __call__(self, system, human):
                self.calls["extract"] += 1
    """,
    "a subclass's method": """
        class Model:
            def __init__(self):
                self.calls = Counter()
        class Translating(Model):
            def __call__(self, system, human):
                self.calls["translate"] += 1
    """,
    "another object's counter in a nested function": """
        class Model:
            def __init__(self):
                self.extractions = Counter()
        def test_x(stack):
            def unreachable(text):
                stack.model.extractions[text] += 1
    """,
    "a module's counter": """
        SEEN = Counter()
        def hook(key):
            SEEN[key] += 1
    """,
    "a with block that is no lock": """
        def setup():
            calls = Counter()
            def transport(request):
                with pytest.raises(ValueError):
                    calls[request] += 1
            return transport
    """,
}

_PASSED = {
    "under a lock": """
        def setup():
            calls = Counter()
            lock = threading.Lock()
            def transport(request):
                with lock:
                    calls[request] += 1
            return transport
    """,
    "under a fake's own lock": """
        class Model:
            def __init__(self):
                self.calls = Counter()
            def __call__(self, kind):
                with self._lock:
                    self.calls[kind] += 1
    """,
    "a local counter": """
        def count(words):
            found = Counter()
            for word in words:
                found[word] += 1
            return found
    """,
    "a coroutine on one event loop": """
        def test_x():
            calls = Counter()
            async def work(item):
                calls["started"] += 1
    """,
    "a test body": """
        def test_x(model):
            model.calls["x"] += 1
    """,
    "a Tally": """
        def setup():
            calls = Tally()
            def transport(request):
                calls.add(request)
            return transport
    """,
}


@pytest.mark.parametrize("source", _REPORTED.values(), ids=_REPORTED)
def test_the_rule_reports_a_shared_change(source: str) -> None:
    assert unshared_changes(textwrap.dedent(source))


@pytest.mark.parametrize("source", _PASSED.values(), ids=_PASSED)
def test_the_rule_passes_a_change_one_thread_makes(source: str) -> None:
    assert unshared_changes(textwrap.dedent(source)) == []
