# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Gremlin compiler and the bytecode checker (docs/design.md §6.6).

No server: the traversals are built from an unconnected source and read
as bytecode. The suites over Gremlin Server and Neptune are
``tests/integration/test_graph_query_conformance.py``.
"""

from __future__ import annotations

import random
from collections.abc import Iterator
from typing import Any

import pytest
from gremlin_python.process.graph_traversal import __
from gremlin_python.process.traversal import Bytecode, Order, Scope
from gremlin_python.structure.graph import Graph
from hypothesis import given, settings

from tests.fixtures.graph_query import (
    CONFORMANCE_PLANS,
    reference_operation,
    validated,
)
from tests.property.test_graph_query_properties import plans
from unified_kg_rag.adapters.graph_query.checks import GREMLIN_DENIED, check_gremlin
from unified_kg_rag.adapters.graph_query.gremlin import (
    GremlinQuery,
    hydrate_traversal,
    profile_traversal,
)
from unified_kg_rag.adapters.retrievers.neptune_retriever import NeptuneRetriever
from unified_kg_rag.domain.models.graph_query import (
    GraphEdgeRecord,
    GraphQueryPlan,
    GraphQueryRequest,
    PathRow,
    PropertyGraph,
)
from unified_kg_rag.domain.retrieval.filters import KindsRule
from unified_kg_rag.domain.retrieval.graph_query import (
    hydrate_keys,
    plan_operation,
    validate_plan,
)
from unified_kg_rag.shared.exceptions import (
    GraphQueryCompileError,
    InvalidGraphQueryError,
)

pytestmark = pytest.mark.unit

LABEL = "Entity-default"
g = Graph().traversal()


def _query(plan_name_or_raw: str | dict, **request: Any) -> GremlinQuery:
    raw = (
        CONFORMANCE_PLANS[plan_name_or_raw]
        if isinstance(plan_name_or_raw, str)
        else plan_name_or_raw
    )
    plan = validated(raw)
    op = plan_operation(plan, scan=False, cap=50)
    fields = {
        "operation": op.operation,
        "vars": op.vars,
        "group_var": op.group_var,
        "group_key": op.group_key,
        "order": op.order,
        "limit": op.limit,
        "hydrate": hydrate_keys(plan),
        **request,
    }
    filters = fields.pop("filters", None)
    # As NeptuneRetriever.aexecute scopes them.
    scoped = NeptuneRetriever._scope_filters_to_label(LABEL, filters)
    return GremlinQuery(
        GraphQueryRequest(plan=plan, filters=filters, **fields),
        LABEL,
        apply_filters=lambda t: NeptuneRetriever._apply_filters(t, scoped),
        edge_rule=None,
        timeout_ms=5000,
    )


def _steps(bytecode: Bytecode) -> Iterator[list[Any]]:
    """Every step instruction, nested ones included."""
    for step in bytecode.step_instructions:
        yield list(step)
        for arg in step[1:]:
            if isinstance(arg, Bytecode):
                yield from _steps(arg)


def _assert_scoped(bytecode: Bytecode) -> None:
    """The invariants the checker enforces, asserted independently of it."""
    names = [s[0] for s in _steps(bytecode)]
    assert not set(names) & GREMLIN_DENIED
    assert bytecode.step_instructions[0] == ["V"]

    def walk(code: Bytecode) -> None:
        steps = code.step_instructions
        for index, step in enumerate(steps):
            if step[0] in ("V", "inV", "outV", "otherV"):
                assert steps[index + 1] == ["hasLabel", LABEL], steps
            if step[0] == "hasLabel":
                assert step[1:] == [LABEL]
            for arg in step[1:]:
                if isinstance(arg, Bytecode):
                    walk(arg)

    walk(bytecode)
    options = bytecode.source_instructions
    assert len(options) == 1 and options[0][0] == "withStrategies"
    assert options[0][1].configuration == {"evaluationTimeout": 5000}


@pytest.mark.parametrize("name", sorted(CONFORMANCE_PLANS))
def test_every_compiled_plan_is_scoped_and_read_only(name: str) -> None:
    _assert_scoped(_query(name).build(g).bytecode)


def test_a_count_is_a_label_scoped_walk_over_distinct_vertices() -> None:
    steps = _query("count_supply_pairs").build(g).bytecode.step_instructions
    names = [s[0] for s in steps]
    assert names[:4] == ["V", "hasLabel", "has", "as"]
    assert steps[2][1] == "type"
    assert ["outE", "SUPPLIES"] in steps
    assert names[-4:] == ["by", "by", "dedup", "count"]
    assert "simplePath" in names


def test_a_variable_hop_is_a_union_of_fixed_chains() -> None:
    steps = _query("two_hop_any").build(g).bytecode.step_instructions
    union = next(s for s in steps if s[0] == "union")
    chains = [arg.step_instructions for arg in union[1:]]
    assert [sum(1 for s in c if s[0] == "otherV") for c in chains] == [1, 2, 3]


VENDOR = {"types": ["VENDOR"]}
BUYER = {"types": ["BUYER"]}
SUPPLIES = {"types": ["SUPPLIES"]}
# Each shape with a hop after a range (a union): local(simplePath()) ends its walk.
A_HOP_AFTER_A_RANGE: dict[str, dict[str, Any]] = {
    "range then fixed": {
        "nodes": [
            {"var": "a", **VENDOR},
            {"var": "b", **BUYER},
            {"var": "c", **VENDOR},
        ],
        "edges": [
            {**SUPPLIES, "direction": "out", "hops": [1, 2]},
            {**SUPPLIES, "direction": "in"},
        ],
        "returns": {"kind": "rows"},
    },
    "two ranges": {
        "nodes": [{"var": "a", **VENDOR}, {"var": "b", **BUYER}, {"var": "c"}],
        "edges": [
            {**SUPPLIES, "direction": "out", "hops": [1, 2]},
            {"direction": "both", "hops": [1, 2]},
        ],
        "returns": {"kind": "count"},
    },
    "a range between fixed hops": {
        "nodes": [
            {"var": "a", **VENDOR},
            {"var": "b", **BUYER},
            {"var": "c"},
            {"var": "d"},
        ],
        "edges": [
            {**SUPPLIES, "direction": "out"},
            {"direction": "out", "hops": [1, 2]},
            {"direction": "in"},
        ],
        "returns": {"kind": "rows"},
    },
    "a fixed length of two after a range": {
        "nodes": [{"var": "a", **VENDOR}, {"var": "b"}, {"var": "c"}],
        "edges": [
            {"direction": "out", "hops": [1, 2]},
            {"direction": "both", "hops": [2, 2]},
        ],
        "returns": {"kind": "group_count", "group_by": {"var": "a"}},
    },
}
# Each shape whose union, if any, is walked last: simplePath() ends its walk.
NO_HOP_AFTER_A_RANGE: dict[str, dict[str, Any]] = {
    "one hop": {
        "nodes": [{"var": "a", **VENDOR}, {"var": "b", **BUYER}],
        "edges": [SUPPLIES],
        "returns": {"kind": "count"},
    },
    "fixed hops only": {
        "nodes": [
            {"var": "a", **VENDOR},
            {"var": "b", **BUYER},
            {"var": "c", **VENDOR},
        ],
        "edges": [
            {**SUPPLIES, "direction": "out"},
            {**SUPPLIES, "direction": "in"},
        ],
        "returns": {"kind": "rows"},
    },
    "a range after a fixed hop": {
        "nodes": [{"var": "a", **VENDOR}, {"var": "b", **BUYER}, {"var": "c"}],
        "edges": [
            {**SUPPLIES, "direction": "out"},
            {"direction": "out", "hops": [1, 2]},
        ],
        "returns": {"kind": "rows"},
    },
    "a range alone, as a path": {
        "nodes": [{"var": "a", **VENDOR}, {"var": "b"}],
        "edges": [{"direction": "both", "hops": [1, 3]}],
        "returns": {"kind": "path"},
    },
}


def _top(query: GremlinQuery) -> list[list[Any]]:
    return [list(s) for s in query.build(g).bytecode.step_instructions]


def _walk_end(steps: list[list[Any]]) -> list[Any]:
    """The step that ends the walk: the last top-level step that is or holds
    a simplePath() (a union's branches aside)."""

    def holds(step: list[Any]) -> bool:
        return step[0] == "simplePath" or (
            step[0] != "union"
            and any(
                isinstance(arg, Bytecode) and ["simplePath"] in arg.step_instructions
                for arg in step[1:]
            )
        )

    ends = [s for s in steps if holds(s)]
    assert ends, steps
    return ends[-1]


def _is_local_simple_path(step: list[Any]) -> bool:
    return (
        step[0] == "local"
        and len(step) == 2
        and isinstance(step[1], Bytecode)
        and step[1].step_instructions == [["simplePath"]]
    )


@pytest.mark.parametrize("name", sorted(A_HOP_AFTER_A_RANGE))
def test_a_hop_after_a_range_ends_the_walk_in_local_simple_path(name: str) -> None:
    steps = _top(_query(A_HOP_AFTER_A_RANGE[name]))
    names = [s[0] for s in steps]
    end = _walk_end(steps)
    # local(), not filter() or where(): on Neptune a simplePath() in those
    # does not filter after a union and a further hop either.
    assert _is_local_simple_path(end), end
    # After the last union, so local(simplePath()) checks the whole walk's path.
    assert steps.index(end) > max(i for i, n in enumerate(names) if n == "union")
    # No top-level simplePath(): on Neptune it would not filter here.
    assert "simplePath" not in names


@pytest.mark.parametrize(
    "raw",
    [
        pytest.param(CONFORMANCE_PLANS["two_hop_any"], id="two_hop_any"),
        *(
            pytest.param(raw, id=name)
            for name, raw in sorted(A_HOP_AFTER_A_RANGE.items())
        ),
    ],
)
def test_every_union_branch_keeps_the_walk_simple(raw: dict[str, Any]) -> None:
    # Each branch ends in its own simplePath(). On Neptune a trailing
    # simplePath() after a union of several branches does not filter. So only
    # the branch checks filter on Neptune when the only union is walked last
    # (two_hop_any). When a hop follows a union, the branch checks end before
    # that hop. On Neptune, neither a trailing simplePath() after that hop nor
    # the branch checks of a later union filter. So local(simplePath()) checks
    # the walk (the test above).
    steps = _top(_query(raw))
    unions = [s for s in steps if s[0] == "union"]
    assert unions
    for union in unions:
        chains = [arg.step_instructions for arg in union[1:]]
        assert len(chains) >= 2 and all(c[-1] == ["simplePath"] for c in chains)


@pytest.mark.parametrize("name", sorted(NO_HOP_AFTER_A_RANGE))
def test_a_walk_with_no_hop_after_a_range_keeps_simple_path(name: str) -> None:
    steps = _top(_query(NO_HOP_AFTER_A_RANGE[name]))
    # simplePath() ends the walk, and there is no local().
    assert _walk_end(steps) == ["simplePath"]
    assert "local" not in [s[0] for s in steps]


def test_a_reversed_walk_is_checked_in_the_order_it_is_walked() -> None:
    # The compiler starts at the last node and runs the edges backwards when
    # that node is linked and the first node is not. So the range of the
    # plan's first edge is walked last.
    raw = {
        "nodes": [
            {"var": "a", **VENDOR},
            {"var": "b", **BUYER},
            {"var": "c", "mention": "Acme"},
        ],
        "edges": [
            {**SUPPLIES, "direction": "out", "hops": [1, 2]},
            {"direction": "in"},
        ],
        "returns": {"kind": "rows"},
    }
    query = _query(raw, linked={"c": ("v1",)})
    assert query.reversed
    # Walked c -> b -> a: the union is walked last, so simplePath() ends the
    # walk.
    assert _walk_end(_top(query)) == ["simplePath"]
    # Unlinked, the same edges are walked a -> b -> c: a hop follows the union.
    unlinked = {
        **raw,
        "nodes": [{"var": "a", **VENDOR}, {"var": "b", **BUYER}, {"var": "c"}],
    }
    end = _walk_end(_top(_query(unlinked)))
    assert _is_local_simple_path(end), end


def test_a_fixed_multi_hop_edge_is_one_chain_without_a_union() -> None:
    # Neptune 1.4 rejects union(chain.simplePath()) with one branch followed
    # by simplePath() ("Exception processing a script"); a fixed length walks
    # its hops in place and the trailing simplePath() keeps it simple.
    plan = {
        "nodes": [
            {
                "var": "a",
                "where": [{"prop": "name", "op": "eq", "value": "Hooli Retail"}],
            },
            {"var": "z", "types": ["PRODUCT"]},
        ],
        "edges": [{"direction": "both", "hops": [2, 2]}],
        "returns": {"kind": "rows", "vars": ["z"]},
    }
    steps = _query(plan).build(g).bytecode.step_instructions
    names = [s[0] for s in steps]
    assert "union" not in names
    assert names.count("otherV") == 2
    assert "simplePath" in names[names.index("otherV") :]


def test_a_linked_last_node_starts_the_walk() -> None:
    query = _query(
        {
            "nodes": [
                {"var": "p", "types": ["PRODUCT"]},
                {"var": "x", "mention": "Acme"},
            ],
            "edges": [{"types": ["MAKES"], "direction": "in"}],
            "returns": {"kind": "rows", "vars": ["p"]},
        },
        linked={"x": ("v1",)},
    )
    assert query.reversed
    steps = query.build(g).bytecode.step_instructions
    # The walk starts at x's linked ids and runs the edge the other way.
    assert steps[2][0] == "has" and steps[2][1] == "id"
    assert ["outE", "MAKES"] in steps


def test_values_travel_as_arguments() -> None:
    injected = "x') .drop() //"
    query = _query(
        {
            "nodes": [
                {"var": "v", "where": [{"prop": "name", "op": "eq", "value": injected}]}
            ],
            "returns": {"kind": "count"},
        }
    )
    steps = query.build(g).bytecode.step_instructions
    has = next(s for s in steps if s[0] == "has" and s[1] == "name")
    assert has[2].value == injected
    assert "drop" not in [s[0] for s in _steps(query.build(g).bytecode)]


def test_the_caller_filters_apply_to_every_bound_vertex() -> None:
    query = _query(
        "count_supply_pairs", filters={"attributes.category": "a", "type": "VENDOR"}
    )
    steps = query.build(g).bytecode.step_instructions
    # A strict has() per filter and node: an entity's own attribute is its
    # attr_<key> property.
    assert sum(1 for s in steps if s[0] == "where") == 0
    assert sum(1 for s in steps if s[:2] == ["has", "attr_category"]) == 2
    assert sum(1 for s in steps if s[:2] == ["has", "type"]) == 4


def test_hydration_and_profile_traversals_are_scoped() -> None:
    _assert_scoped(hydrate_traversal(g, LABEL, ["v1"], ["name"], 5000).bytecode)
    _assert_scoped(profile_traversal(g, LABEL, 10, 5, 5000).bytecode)


def _bad(build) -> Bytecode:
    return build(g.with_("evaluationTimeout", 5000)).bytecode


@pytest.mark.parametrize(
    "build",
    [
        pytest.param(lambda s: s.V().hasLabel(LABEL).drop(), id="drop"),
        pytest.param(
            lambda s: s.V().hasLabel(LABEL).property("name", "x"), id="property"
        ),
        pytest.param(lambda s: s.addV(LABEL), id="addV"),
        pytest.param(lambda s: s.E(), id="E-start"),
        pytest.param(lambda s: s.V(), id="no-label"),
        pytest.param(lambda s: s.V().hasLabel("Entity-other"), id="other-label"),
        pytest.param(lambda s: s.V().hasLabel(LABEL, "Entity-other"), id="two-labels"),
        pytest.param(lambda s: s.V("Entity-default:v1").hasLabel(LABEL), id="V-ids"),
        pytest.param(lambda s: s.V().hasLabel(LABEL).out(), id="out-unscoped"),
        pytest.param(lambda s: s.V().hasLabel(LABEL).outE().inV(), id="inV-unscoped"),
        pytest.param(
            lambda s: s.V().hasLabel(LABEL).union(__.outE().otherV()),
            id="nested-unscoped",
        ),
        pytest.param(
            lambda s: s.V().hasLabel(LABEL).where(__.V().hasLabel("Entity-x")),
            id="nested-V",
        ),
        pytest.param(
            lambda s: s.V().hasLabel(LABEL).sideEffect(__.drop()), id="side-effect"
        ),
        pytest.param(lambda s: s.V().hasLabel(LABEL).inject(1), id="inject"),
        pytest.param(
            lambda s: s.V().hasLabel(LABEL).coalesce(__.addE("X")), id="nested-write"
        ),
        pytest.param(
            lambda s: s.V()
            .hasLabel(LABEL)
            .project("x")
            .by(lambda: ("it.property('x', 'y'); 1", "gremlin-groovy")),
            id="lambda",
        ),
        pytest.param(
            lambda s: s.V().hasLabel(LABEL).has("~label", "Entity-other"),
            id="hidden-token",
        ),
        pytest.param(
            lambda s: s.V().hasLabel(LABEL).has("name", object()), id="object-arg"
        ),
        # Neither allowed nor named as denied: the allowlist refuses it (an
        # unbounded walk out of the step caps).
        pytest.param(
            lambda s: s.V().hasLabel(LABEL).repeat(__.both().hasLabel(LABEL)),
            id="repeat",
        ),
        pytest.param(
            lambda s: s.V()
            .hasLabel(LABEL)
            .union(__.repeat(__.both().hasLabel(LABEL)).times(2)),
            id="nested-repeat",
        ),
    ],
)
def test_the_checker_refuses_writes_and_escapes(build) -> None:
    with pytest.raises(GraphQueryCompileError):
        check_gremlin(_bad(build), LABEL)


def test_the_checker_refuses_another_source_instruction() -> None:
    with pytest.raises(GraphQueryCompileError):
        check_gremlin(g.withSideEffect("a", 1).V().hasLabel(LABEL), LABEL)
    with pytest.raises(GraphQueryCompileError):
        check_gremlin(g.with_("x", 1).V().hasLabel(LABEL), LABEL)
    check_gremlin(g.with_("evaluationTimeout", 1).V().hasLabel(LABEL), LABEL)


@settings(max_examples=200)
@given(plans())
def test_every_valid_plan_compiles_to_a_checked_traversal(raw: dict) -> None:
    from tests.fixtures.graph_query import procurement_graph, profile_of

    try:
        plan = validate_plan(
            GraphQueryPlan.model_validate(raw),
            profile_of(procurement_graph()),
            max_hops=4,
        )
    except InvalidGraphQueryError:
        return
    for scan in (False, True):
        op = plan_operation(plan, scan=scan, cap=10)
        query = GremlinQuery(
            GraphQueryRequest(
                plan=plan,
                operation=op.operation,
                vars=op.vars,
                group_var=op.group_var,
                group_key=op.group_key,
                order=op.order,
                limit=op.limit,
            ),
            LABEL,
            apply_filters=lambda t: t,
            edge_rule=KindsRule(("seed_graph", "document")),
            timeout_ms=5000,
        )
        _assert_scoped(query.build(g).bytecode)


def _a_hop_follows_a_union(steps: list[list[Any]]) -> bool:
    """Whether a later hop (an incident-edge step or another union) follows
    a top-level union(). It reads the compiled form, not the plan."""
    names = [s[0] for s in steps]
    if "union" not in names:
        return False
    after = names[names.index("union") + 1 :]
    return any(name in ("outE", "inE", "bothE", "union") for name in after)


@settings(max_examples=200)
@given(plans())
def test_every_valid_plan_ends_its_walk_as_its_bytecode_needs(raw: dict) -> None:
    try:
        query = _query(raw)
    except InvalidGraphQueryError:
        return
    steps = _top(query)
    end = _walk_end(steps)
    # _a_hop_follows_a_union reads the compiled form, which Neptune's answers
    # depend on, and not the compiler's own condition.
    if _a_hop_follows_a_union(steps):
        assert _is_local_simple_path(end), end
        assert "simplePath" not in [s[0] for s in steps]
    else:
        assert end == ["simplePath"]
        assert "local" not in [s[0] for s in steps]


def test_groups_of_an_integral_float_and_its_int_are_one() -> None:
    """The server groups 5 and 5.0 apart; the decoded groups merge them."""
    query = _query(
        {
            "nodes": [{"var": "v", "types": ["VENDOR"]}],
            "returns": {
                "kind": "group_count",
                "group_by": {"var": "v", "prop": "rank"},
            },
        }
    )
    decoded = query.decode([{5.0: 2}, {7.5: 2}, {5: 1}, {True: 9}])
    assert [(g.key, g.count) for g in decoded["groups"]] == [
        (5, 3),
        (7.5, 2),
        (True, 9),
    ]
    assert type(decoded["groups"][0].key) is int


# Hop ranges up to the grammar's 4 hops, each walked from the first node
# and, with only the last node linked, from the last node (a reversed walk).
PATH_CASES = [
    pytest.param(hops, linked_last, id=f"{hops[0]}-{hops[1]}{suffix}")
    for hops in ([1, 1], [1, 3], [3, 3], [1, 4], [4, 4])
    for linked_last, suffix in ((False, ""), (True, "-from-the-last-node"))
]


def _path_query(
    hops: list[int], linked_last: bool, linked: tuple[str, ...]
) -> GremlinQuery:
    buyer: dict[str, Any] = {"var": "b", **BUYER}
    if linked_last:
        buyer["mention"] = "Acme"
    raw = {
        "nodes": [{"var": "a", **VENDOR}, buyer],
        "edges": [{**SUPPLIES, "hops": hops}],
        "returns": {"kind": "path"},
    }
    query = _query(raw, linked={"b": linked} if linked_last else {})
    assert query.reversed is linked_last
    return query


def _order_keys(query: GremlinQuery) -> list[Bytecode]:
    """The traversals of the paths' order() step, in their order."""
    steps = _top(query)
    start = [s[0] for s in steps].index("order")
    assert steps[-1][0] == "limit"
    keys = steps[start + 1 : -1]
    assert all(s[0] == "by" and s[2] == Order.asc for s in keys), keys
    return [s[1] for s in keys]


def _run(code: Bytecode, stream: list[Any]) -> list[Any]:
    """What ``code`` yields from ``stream`` by TinkerPop's semantics of the
    steps the order keys use. A select() from anything but a map fails."""
    for name, *args in code.step_instructions:
        if name == "unfold":
            assert all(isinstance(item, list) for item in stream), stream
            stream = [obj for item in stream for obj in item]
        elif name == "skip":
            stream = stream[args[0] :]
        elif name == "limit":
            stream = stream[: args[0]]
        elif name == "select":
            assert all(isinstance(item, dict) for item in stream), stream
            stream = [item[args[0]] for item in stream]
        elif name == "count" and args == [Scope.local]:
            stream = [len(item) for item in stream]
        elif name == "coalesce":
            stream = [value for item in stream for value in _first(args, item)]
        elif name == "constant":
            stream = [args[0] for _ in stream]
        else:
            raise AssertionError(f"no model of {name}{args}")
    return stream


def _first(children: list[Bytecode], item: Any) -> list[Any]:
    """coalesce(): what the first child that yields anything yields."""
    for child in children:
        if out := _run(child, [item]):
            return out
    return []


def _projected(path: PathRow, reversed_walk: bool) -> list[Any]:
    """What ``path().by(values(ID)).by(edge projection)`` holds for
    ``path``: its vertex ids and edge maps in walk order."""
    vertices = list(path.vertex_ids)
    edges = [{"id": e.id, "type": e.type, "source": e.source_id} for e in path.edges]
    if reversed_walk:
        vertices.reverse()
        edges.reverse()
    objects: list[Any] = [vertices[0]]
    for edge, vertex in zip(edges, vertices[1:], strict=True):
        objects += [edge, vertex]
    return objects


def _path_graph() -> PropertyGraph:
    """A seeded graph of three vertex types and SUPPLIES edges, some of
    them parallel, with ids that do not follow the order of writing."""
    rng = random.Random(11)
    kinds = ("VENDOR", "BUYER", "PRODUCT")
    vertices = {
        f"{rng.choice('pqrs')}{n:02d}": {"type": [kinds[n % 3]]} for n in range(14)
    }
    for vid, value_map in vertices.items():
        value_map["id"] = [vid]
    ids = list(vertices)
    ends = [tuple(rng.sample(ids, 2)) for _ in range(24)]
    ends += rng.sample(ends, 12)
    vendors, buyers = (ids[0], ids[3]), (ids[1], ids[4])
    ends += [(v, b) for v in vendors for b in buyers]
    ends += [(b, v) for v in vendors for b in buyers]
    ends += [(vendors[0], buyers[0]), (buyers[0], vendors[0])]
    edges = [
        GraphEdgeRecord(
            id=f"e{rng.randrange(1000):03d}-{n}",
            type="SUPPLIES",
            source_id=source,
            target_id=target,
        )
        for n, (source, target) in enumerate(ends)
    ]
    return PropertyGraph(vertices=vertices, edges=edges)


@pytest.mark.parametrize(("hops", "linked_last"), PATH_CASES)
def test_the_paths_order_keys_order_paths_as_the_domain(
    hops: list[int], linked_last: bool
) -> None:
    """The order() keys, run on each path the server would hold, sort the
    paths as the domain orders them: by length, then the vertex ids in the
    plan's order, then the edge ids, on forward and reversed walks."""
    graph = _path_graph()
    buyers = tuple(v for v, m in graph.vertices.items() if m["type"] == ["BUYER"])
    query = _path_query(hops, linked_last, buyers)
    uncut = query.request.model_copy(update={"limit": 10**6})
    want = list(reference_operation(uncut, graph).paths)
    # Ties the length alone leaves: paths of one length, and paths through
    # the same vertices over parallel edges.
    assert len({len(p.vertex_ids) for p in want}) < len(want)
    assert len({p.vertex_ids for p in want}) < len(want)
    rows = [_projected(p, query.reversed) for p in want]
    random.Random(11).shuffle(rows)  # the server's own order
    # The decoder reads the projection back.
    assert {query.decode([row])["paths"][0] for row in rows} == set(want)
    # Cut by length alone (equal keys keep the server's order), the paths
    # would come in another order than the domain's.
    by_length = sorted(rows, key=len)
    assert [query.decode([row])["paths"][0] for row in by_length] != want
    keys = _order_keys(query)

    def key(row: list[Any]) -> tuple[Any, ...]:
        values = [_run(k, [row]) for k in keys]
        # One value each: a key that yields none drops the path. A server
        # takes a key's first value; the model also refuses a second one.
        assert all(len(v) == 1 for v in values), values
        return tuple(v[0] for v in values)

    got = [query.decode([row])["paths"][0] for row in sorted(rows, key=key)]
    assert got == want
