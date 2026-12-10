"""
The JSON-LD serializer writes values in the context a reader reads them in.

A term can carry a scoped context. As a property, its context applies to the
values of the term; as a type, its context applies to the properties of the
node, but not to the list objects among their values (Expansion Algorithm,
JSON-LD 1.1 Processing Algorithms and API, section 5.1.2, steps 3, 4.2, 7, 8
and 11). The expected outputs were also read back with pyld 3.3.0, which
gives the input graph for each, except that it fails on a scoped context that
sets ``@language`` to null.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from rdflib import RDF, BNode, Graph, Literal, Namespace
from rdflib.collection import Collection
from rdflib.compare import isomorphic
from rdflib.plugins.shared.jsonld.context import Context
from rdflib.term import Node

EX = Namespace("http://example.org/")
OTHER = Namespace("http://other.org/")

LABEL_DE = {
    "@vocab": str(EX),
    "@language": "en",
    "label": {"@id": str(EX.label), "@context": {"@language": "de"}},
}
LABEL_NO_LANGUAGE = {
    "@vocab": str(EX),
    "@language": "en",
    "label": {"@id": str(EX.label), "@context": {"@language": None}},
}
PERSON_DE = {
    "@vocab": str(EX),
    "@language": "en",
    "Person": {"@id": str(EX.Person), "@context": {"@language": "de"}},
}
# Applied in lexicographical order, so B's language is the one that holds.
TWO_TYPES = {
    "@vocab": str(EX),
    "@language": "en",
    "A": {"@id": str(EX.A), "@context": {"@language": "fr"}},
    "B": {"@id": str(EX.B), "@context": {"@language": "de"}},
}
KIND_OTHER_VOCAB = {
    "@vocab": str(EX),
    "kind": {
        "@id": str(EX.kind),
        "@type": "@vocab",
        "@context": {"@vocab": str(OTHER)},
    },
}
PERSON_OTHER_NAME = {
    "@vocab": str(EX),
    "Person": {"@id": str(EX.Person), "@context": {"name": str(OTHER.name)}},
}
PERSON_DE_PROPAGATED = {
    "@vocab": str(EX),
    "@language": "en",
    "Person": {
        "@id": str(EX.Person),
        "@context": {"@propagate": True, "@language": "de"},
    },
}
# X does not propagate and Y does: list objects revert to before X.
X_THEN_Y = {
    "@vocab": str(EX),
    "@language": "en",
    "X": {"@id": str(EX.X), "@context": {"@language": "de"}},
    "Y": {"@id": str(EX.Y), "@context": {"@propagate": True, "@language": "fr"}},
}
# Terms of the outer context that the type-scoped context redefines.
PERSON_REDEFINES = {
    "@vocab": str(EX),
    "name": str(EX.name),
    "dt": str(EX.dt),
    "Person": {
        "@id": str(EX.Person),
        "@context": {"name": str(OTHER.name), "dt": str(OTHER.dt)},
    },
}
# A term "label" whose type-scoped redefinition has another scoped context.
LABEL_DE_PERSON_FR = {
    "@vocab": str(EX),
    "label": {"@id": str(EX.label), "@context": {"@language": "de"}},
    "Person": {
        "@id": str(EX.Person),
        "@context": {"label": {"@id": str(EX.label), "@context": {"@language": "fr"}}},
    },
}
SEQ_DE = {
    "@vocab": str(EX),
    "@language": "en",
    "seq": {
        "@id": str(EX.seq),
        "@container": "@list",
        "@context": {"@language": "de"},
    },
}


def _list(g: Graph, *members: Node) -> BNode:
    head = BNode()
    Collection(g, head, list(members))
    return head


def _graph(
    *triples: tuple[Node, Node, Node], lists: dict[Node, list[Node]] | None = None
) -> Graph:
    g = Graph()
    for triple in triples:
        g.add(triple)
    for p, members in (lists or {}).items():
        g.add((EX.s, p, _list(g, *members)))
    return g


@pytest.mark.parametrize(
    ("context", "graph", "expected"),
    [
        pytest.param(
            LABEL_DE,
            _graph((EX.s, EX.label, Literal("Hello", lang="en"))),
            {"label": {"@language": "en", "@value": "Hello"}},
            id="property-scoped-other-language",
        ),
        pytest.param(
            LABEL_DE,
            _graph((EX.s, EX.label, Literal("Hallo", lang="de"))),
            {"label": "Hallo"},
            id="property-scoped-language",
        ),
        pytest.param(
            LABEL_NO_LANGUAGE,
            _graph((EX.s, EX.label, Literal("Hello", lang="en"))),
            {"label": {"@language": "en", "@value": "Hello"}},
            id="property-scoped-no-language",
        ),
        pytest.param(
            LABEL_NO_LANGUAGE,
            _graph((EX.s, EX.label, Literal("x"))),
            {"label": "x"},
            id="property-scoped-no-language-plain",
        ),
        pytest.param(
            SEQ_DE,
            _graph(lists={EX.seq: [Literal("Hello", lang="en")]}),
            {"seq": [{"@language": "en", "@value": "Hello"}]},
            id="property-scoped-list-container",
        ),
        pytest.param(
            KIND_OTHER_VOCAB,
            _graph((EX.s, EX.kind, EX.Thing)),
            {"kind": str(EX.Thing)},
            id="property-scoped-vocab",
        ),
        pytest.param(
            PERSON_DE,
            _graph(
                (EX.s, RDF.type, EX.Person),
                (EX.s, EX.name, Literal("Hello", lang="en")),
            ),
            {"@type": "Person", "name": {"@language": "en", "@value": "Hello"}},
            id="type-scoped-language",
        ),
        pytest.param(
            PERSON_OTHER_NAME,
            _graph(
                (EX.s, RDF.type, EX.Person),
                (EX.s, EX.name, Literal("x")),
            ),
            {"@type": "Person", str(EX.name): "x"},
            id="type-scoped-term",
        ),
        pytest.param(
            TWO_TYPES,
            _graph(
                (EX.s, RDF.type, EX.A),
                (EX.s, RDF.type, EX.B),
                (EX.s, EX.name, Literal("Hallo", lang="de")),
            ),
            {"@type": ["A", "B"], "name": "Hallo"},
            id="two-type-scoped",
        ),
        pytest.param(
            PERSON_DE_PROPAGATED,
            _graph(
                (EX.s, RDF.type, EX.Person),
                lists={EX.seq: [Literal("Hallo", lang="de")]},
            ),
            {"@type": "Person", "seq": {"@list": ["Hallo"]}},
            id="type-scoped-propagated-list-object",
        ),
        pytest.param(
            X_THEN_Y,
            _graph(
                (EX.s, RDF.type, EX.X),
                (EX.s, RDF.type, EX.Y),
                lists={EX.seq: [Literal("Bonjour", lang="fr")]},
            ),
            {
                "@type": ["X", "Y"],
                "seq": {"@list": [{"@language": "fr", "@value": "Bonjour"}]},
            },
            id="type-scoped-propagated-after-not-propagated",
        ),
        pytest.param(
            PERSON_REDEFINES,
            _graph(
                (EX.s, RDF.type, EX.Person),
                (EX.s, EX.name, Literal("x")),
            ),
            {"@type": "Person", str(EX.name): "x"},
            id="type-scoped-redefined-term",
        ),
        pytest.param(
            PERSON_REDEFINES,
            _graph(
                (EX.s, RDF.type, EX.Person),
                (EX.s, EX.p, Literal("v", datatype=EX.dt)),
            ),
            {"@type": "Person", "p": {"@type": str(EX.dt), "@value": "v"}},
            id="type-scoped-redefined-datatype",
        ),
        pytest.param(
            PERSON_DE,
            _graph(
                (EX.s, RDF.type, EX.Person),
                lists={EX.seq: [Literal("Hallo", lang="de")]},
            ),
            {
                "@type": "Person",
                "seq": {"@list": [{"@language": "de", "@value": "Hallo"}]},
            },
            id="type-scoped-list-object",
        ),
        pytest.param(
            {
                "@vocab": str(EX),
                "items": "@list",
                "C": str(EX.C),
                "T": {"@id": str(EX.T), "@context": {"items": str(OTHER.items)}},
            },
            _graph(
                (EX.s, RDF.type, EX.C),
                (EX.s, RDF.type, EX.T),
                lists={EX.seq: [Literal("a"), Literal("b")]},
            ),
            {"@type": ["C", "T"], "seq": {"items": ["a", "b"]}},
            id="type-scoped-redefined-list-alias",
        ),
    ],
)
def test_values_are_written_in_the_scoped_context(
    context: dict[str, Any],
    graph: Graph,
    expected: dict[str, Any],
) -> None:
    serialized = graph.serialize(format="json-ld", context=context)
    data = json.loads(serialized)

    del data["@context"]
    if isinstance(data.get("@type"), list):
        data["@type"].sort()
    assert data == {"@id": str(EX.s), **expected}
    parsed = Graph().parse(data=serialized, format="json-ld")
    assert isomorphic(parsed, graph)


@pytest.mark.parametrize("typed_first", [True, False])
def test_a_term_redefined_in_a_type_scoped_context(typed_first: bool) -> None:
    typed: list[tuple[Node, Node, Node]] = [
        (EX.a, RDF.type, EX.Person),
        (EX.a, EX.label, Literal("x", lang="fr")),
    ]
    untyped: list[tuple[Node, Node, Node]] = [
        (EX.b, EX.label, Literal("Bonjour", lang="fr"))
    ]
    graph = _graph(*(typed + untyped if typed_first else untyped + typed))

    data = graph.serialize(format="json-ld", context=LABEL_DE_PERSON_FR)

    assert isomorphic(Graph().parse(data=data, format="json-ld"), graph)


def test_a_context_object_keeps_its_scoped_contexts() -> None:
    """Given as a Context, the context is written with Context.to_dict, which
    must keep the scoped contexts the values are written in."""
    graph = _graph((EX.s, EX.label, Literal("Hallo", lang="de")))

    data = graph.serialize(format="json-ld", context=Context(LABEL_DE))

    assert json.loads(data)["label"] == "Hallo"
    assert isomorphic(Graph().parse(data=data, format="json-ld"), graph)


def test_two_scoped_contexts_import_one_context(tmp_path: Path) -> None:
    """Each scoped context is merged into its own copy of the imported
    context (Context Processing Algorithm, step 5.6.8), so p's @language does
    not change q's."""
    imported = tmp_path / "en.jsonld"
    imported.write_text(json.dumps({"@context": {"@language": "en"}}))
    url = imported.as_uri()
    context = {
        "@vocab": str(EX),
        "p": {"@id": str(EX.p), "@context": {"@import": url, "@language": "de"}},
        "q": {"@id": str(EX.q), "@context": {"@import": url}},
    }
    doc = {"@context": context, "@id": str(EX.s), "p": "a", "q": "b"}

    parsed = Graph().parse(data=json.dumps(doc), format="json-ld")

    assert set(parsed.predicate_objects(EX.s)) == {
        (EX.p, Literal("a", lang="de")),
        (EX.q, Literal("b", lang="en")),
    }

    graph = _graph(
        (EX.s, EX.p, Literal("a", lang="de")), (EX.s, EX.q, Literal("b", lang="de"))
    )
    data = json.loads(graph.serialize(format="json-ld", context=context))

    del data["@context"]
    assert data == {
        "@id": str(EX.s),
        "p": "a",
        "q": {"@language": "de", "@value": "b"},
    }
