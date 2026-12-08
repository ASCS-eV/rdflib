"""
A JSON-LD graph object without ``@id`` names a graph with a new blank node
(JSON-LD 1.1, section 9.4 Graph Objects; Processing Algorithms and API, Node
Map Generation steps 6.2 and 6.10). Only a top-level map whose sole entry is
``@graph`` holds the default graph (expand() step 8.1).
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from rdflib import BNode, Dataset, Graph, Namespace
from rdflib.compare import isomorphic

Q = Namespace("urn:quad:")

ALICE = {"@id": "http://example.org/alice", "http://example.org/name": "Alice"}
ALICE_NQ = '<http://example.org/alice> <http://example.org/name> "Alice"'


def _quads_as_graph(ds: Dataset) -> Graph:
    """Each quad as a blank node, so that isomorphism also matches graph names."""
    g = Graph()
    for s, p, o, c in ds.quads():
        assert c is not None
        q = BNode()
        g += [(q, Q.s, s), (q, Q.p, p), (q, Q.o, o), (q, Q.g, c)]
    return g


@pytest.mark.parametrize(
    ["data", "expected"],
    [
        pytest.param(
            {"@id": "http://example.org/s", "http://example.org/p": {"@graph": ALICE}},
            f"<http://example.org/s> <http://example.org/p> _:g .\n{ALICE_NQ} _:g .",
            id="property-value",
        ),
        pytest.param(
            {
                "@context": {
                    "@version": 1.1,
                    "p": {"@id": "http://example.org/p", "@container": "@graph"},
                },
                "@id": "http://example.org/s",
                "p": {"@graph": ALICE},
            },
            f"<http://example.org/s> <http://example.org/p> _:g1 .\n{ALICE_NQ} _:g2 .",
            id="in-graph-container",
        ),
        pytest.param(
            {"http://example.org/p": "x", "@graph": ALICE},
            f'_:g <http://example.org/p> "x" .\n{ALICE_NQ} _:g .',
            id="top-level-with-property",
        ),
        pytest.param([{"@graph": ALICE}], f"{ALICE_NQ} _:g .", id="top-level-array"),
        pytest.param(
            {"@graph": [{"@graph": ALICE}]}, f"{ALICE_NQ} _:g .", id="nested-graph"
        ),
        pytest.param(
            {
                "@context": {
                    "@version": 1.1,
                    "j": {"@id": "http://example.org/j", "@type": "@json"},
                },
                "j": {"@context": {}, "@language": "en"},
                "@graph": ALICE,
            },
            '_:g <http://example.org/j> "{\\"@context\\":{},\\"@language\\":\\"en\\"}"'
            "^^<http://www.w3.org/1999/02/22-rdf-syntax-ns#JSON> .\n"
            f"{ALICE_NQ} _:g .",
            id="top-level-with-json-literal",
        ),
        pytest.param({"@graph": ALICE}, f"{ALICE_NQ} .", id="top-level-default"),
        pytest.param(
            {
                "@context": {
                    "@version": 1.1,
                    "q": {"@id": "http://example.org/q", "@context": {"v": "@value"}},
                },
                "q": {"v": None},
                "@graph": ALICE,
            },
            f"{ALICE_NQ} .",
            id="top-level-null-value-in-scoped-context",
        ),
        pytest.param(
            {"@context": {"@version": 1.1}, "@nest": {"@graph": ALICE}},
            f"{ALICE_NQ} .",
            id="top-level-graph-in-nest",
        ),
        pytest.param(
            {"@context": {"g": "@graph"}, "g": ALICE, "comment": "dropped"},
            f"{ALICE_NQ} .",
            id="top-level-alias-and-dropped-key",
        ),
        pytest.param(
            {"http://example.org/p": None, "@graph": ALICE},
            f"{ALICE_NQ} .",
            id="top-level-null-property",
        ),
        pytest.param(
            {"@foo": "x", "@graph": ALICE},
            f"{ALICE_NQ} .",
            id="top-level-keyword-like-key",
        ),
        pytest.param(
            {"@context": {"@version": 1.1}, "@nest": {}, "@graph": ALICE},
            f"{ALICE_NQ} .",
            id="top-level-empty-nest",
        ),
        pytest.param(
            {"@context": {"@version": 1.1, "n": "@nest"}, "n": {}, "@graph": ALICE},
            f"{ALICE_NQ} .",
            id="top-level-empty-nest-alias",
        ),
        pytest.param(
            {"@reverse": {}, "@graph": ALICE},
            f"{ALICE_NQ} .",
            id="top-level-empty-reverse",
        ),
        pytest.param(
            {"@reverse": {"r": {"@id": "http://example.org/x"}}, "@graph": ALICE},
            f"{ALICE_NQ} .",
            id="top-level-reverse-unmapped",
        ),
        pytest.param(
            {"@reverse": {"http://example.org/r": None}, "@graph": ALICE},
            f"{ALICE_NQ} .",
            id="top-level-reverse-null",
        ),
        pytest.param(
            {
                "@reverse": {"http://example.org/r": {"@id": "http://example.org/x"}},
                "@graph": ALICE,
            },
            f"<http://example.org/x> <http://example.org/r> _:g .\n{ALICE_NQ} _:g .",
            id="top-level-reverse-property",
        ),
        pytest.param(
            {"@index": "i", "@graph": ALICE}, f"{ALICE_NQ} _:g .", id="top-level-index"
        ),
        pytest.param(
            {"@context": {"ix": "@index"}, "ix": "i", "@graph": ALICE},
            f"{ALICE_NQ} _:g .",
            id="top-level-index-alias",
            marks=pytest.mark.xfail(
                reason="Context does not define an alias of @index", strict=True
            ),
        ),
        pytest.param(
            {"@language": "en", "@graph": ALICE},
            f"{ALICE_NQ} _:g .",
            id="top-level-language",
        ),
        pytest.param(
            {"@context": {"@version": 1.1}, "@direction": "ltr", "@graph": ALICE},
            f"{ALICE_NQ} _:g .",
            id="top-level-direction",
        ),
        pytest.param(
            {
                "@context": {"@version": 1.1},
                "@nest": {"http://example.org/p": "x"},
                "@graph": ALICE,
            },
            f'_:g <http://example.org/p> "x" .\n{ALICE_NQ} _:g .',
            id="top-level-nested-property",
        ),
        pytest.param(
            # Expansion keeps an empty @type array (step 13.4.16); pyld drops it.
            {"@type": [], "@graph": ALICE},
            f"{ALICE_NQ} _:g .",
            id="top-level-empty-type",
        ),
        pytest.param(
            {
                "@context": {
                    "@version": 1.1,
                    "p": {
                        "@id": "http://example.org/p",
                        "@container": ["@graph", "@index"],
                    },
                },
                "@id": "http://example.org/s",
                "p": {"i": {"@id": "http://example.org/g", "@graph": ALICE}},
            },
            "<http://example.org/s> <http://example.org/p> <http://example.org/g> .\n"
            f"{ALICE_NQ} <http://example.org/g> .",
            id="graph-index-map-own-id",
        ),
        pytest.param(
            {
                "@context": {
                    "@version": 1.1,
                    "p": {
                        "@id": "http://example.org/p",
                        "@container": ["@graph", "@id"],
                    },
                },
                "@id": "http://example.org/s",
                "p": {
                    "http://example.org/k": {
                        "@id": "http://example.org/g",
                        "@graph": ALICE,
                    }
                },
            },
            "<http://example.org/s> <http://example.org/p> <http://example.org/g> .\n"
            f"{ALICE_NQ} <http://example.org/g> .",
            id="graph-id-map-own-id",
        ),
        pytest.param(
            {
                "@context": {
                    "@version": 1.1,
                    "p": {
                        "@id": "http://example.org/p",
                        "@container": ["@graph", "@index"],
                    },
                },
                "@id": "http://example.org/s",
                "p": {"i": {"@graph": ALICE}},
            },
            f"<http://example.org/s> <http://example.org/p> _:g .\n{ALICE_NQ} _:g .",
            id="graph-index-map",
        ),
        pytest.param(
            {
                "@context": {
                    "@version": 1.1,
                    "p": {
                        "@id": "http://example.org/p",
                        "@container": ["@graph", "@id"],
                    },
                },
                "@id": "http://example.org/s",
                "p": {"http://example.org/g": {"@graph": ALICE}},
            },
            "<http://example.org/s> <http://example.org/p> <http://example.org/g> .\n"
            f"{ALICE_NQ} <http://example.org/g> .",
            id="graph-id-map",
        ),
    ],
)
def test_graph_object_graph_name(data: Any, expected: str) -> None:
    ds = Dataset().parse(data=json.dumps(data), format="json-ld")
    expected_ds = Dataset().parse(data=expected, format="nquads")
    assert isomorphic(_quads_as_graph(ds), _quads_as_graph(expected_ds)), ds.serialize(
        format="nquads"
    )


@pytest.mark.parametrize(
    ["version", "expected"],
    [(1.0, f"{ALICE_NQ} ."), (1.1, f"{ALICE_NQ} _:g .")],
    ids=["1.0", "1.1"],
)
def test_direction_counts_only_in_json_ld_1_1(version: float, expected: str) -> None:
    """JSON-LD 1.0 expansion drops @direction (step 13.4.9.1), so a value with
    only @language and @direction is null there, and the top-level map holds
    the default graph. In JSON-LD 1.1 the value makes the map a node."""
    data = {
        "@context": {"q": "http://example.org/q"},
        "q": {"@language": "en", "@direction": "ltr"},
        "@graph": ALICE,
    }
    ds = Dataset().parse(data=json.dumps(data), format="json-ld", version=version)
    expected_ds = Dataset().parse(data=expected, format="nquads")
    assert isomorphic(_quads_as_graph(ds), _quads_as_graph(expected_ds))


@pytest.mark.parametrize(
    "entry",
    [{"@direction": "ltr"}, {"@included": [{"@id": "http://example.org/b"}]}],
    ids=["direction", "included"],
)
@pytest.mark.parametrize(
    ["version", "expected"],
    [(1.0, f"{ALICE_NQ} ."), (1.1, f"{ALICE_NQ} _:g .")],
    ids=["1.0", "1.1"],
)
def test_top_level_keyword_counts_only_in_json_ld_1_1(
    entry: dict[str, Any], version: float, expected: str
) -> None:
    """JSON-LD 1.0 expansion drops @direction and @included (steps 13.4.9.1
    and 13.4.6.1), so next to @graph they leave the default graph. In JSON-LD
    1.1 they make the top-level map a node."""
    data = {**entry, "@graph": ALICE}
    ds = Dataset().parse(data=json.dumps(data), format="json-ld", version=version)
    expected_ds = Dataset().parse(data=expected, format="nquads")
    assert isomorphic(_quads_as_graph(ds), _quads_as_graph(expected_ds))
