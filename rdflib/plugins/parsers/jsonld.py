"""
This parser will interpret a JSON-LD document as an RDF Graph. See http://json-ld.org/

Example:
    ```python
    >>> from rdflib import Graph, URIRef, Literal
    >>> test_json = '''
    ... {
    ...     "@context": {
    ...         "dc": "http://purl.org/dc/terms/",
    ...         "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
    ...         "rdfs": "http://www.w3.org/2000/01/rdf-schema#"
    ...     },
    ...     "@id": "http://example.org/about",
    ...     "dc:title": {
    ...         "@language": "en",
    ...         "@value": "Someone's Homepage"
    ...     }
    ... }
    ... '''
    >>> g = Graph().parse(data=test_json, format='json-ld')
    >>> list(g) == [(URIRef('http://example.org/about'),
    ...     URIRef('http://purl.org/dc/terms/title'),
    ...     Literal("Someone's Homepage", lang='en'))]
    True

    ```
"""

# From: https://github.com/RDFLib/rdflib-jsonld/blob/feature/json-ld-1.1/rdflib_jsonld/parser.py

# NOTE: This code reads the entire JSON object into memory before parsing, but
# we should consider streaming the input to deal with arbitrarily large graphs.
from __future__ import annotations

import math
import secrets
import warnings
from collections.abc import Iterable
from decimal import Decimal
from typing import TYPE_CHECKING, Any, Optional, Union

import rdflib.parser
from rdflib.graph import Dataset, Graph
from rdflib.namespace import RDF, XSD
from rdflib.parser import InputSource, URLInputSource
from rdflib.term import (
    BNode,
    IdentifiedNode,
    Literal,
    Node,
    URIRef,
    _float_lexical,
    _is_valid_langtag,
)

from ..shared.jsonld.context import (
    _KEYWORD_FORM,
    NODE_KEYS,
    UNDEF,
    Context,
    Defined,
    Term,
)
from ..shared.jsonld.errors import INVALID_LANGUAGE_MAP_VALUE, INVALID_TYPED_VALUE
from ..shared.jsonld.keys import (
    CONTEXT,
    DIRECTION,
    GRAPH,
    ID,
    INCLUDED,
    INDEX,
    JSON,
    KEYWORDS,
    LANG,
    LIST,
    NEST,
    NONE,
    REV,
    SET,
    TYPE,
    VALUE,
    VOCAB,
)
from ..shared.jsonld.util import (
    _SCHEME,
    VOCAB_DELIMS,
    context_from_urlinputsource,
    json,
    number_datatype,
    source_to_json,
)

__all__ = ["JsonLDParser", "to_rdf"]

TYPE_TERM = Term(str(RDF.type), TYPE, VOCAB)

ALLOW_LISTS_OF_LISTS = True  # NOTE: Not allowed in JSON-LD 1.0


def _number_literal(value: int | float) -> Literal:
    """Return the literal for a JSON number without a datatype.

    The datatype follows the value, not the Python type: `1.0` is the
    integer 1 (see `number_datatype`).
    """
    if number_datatype(value) == XSD.integer:
        return Literal(int(value))
    return Literal(_double_lexical(value), datatype=XSD.double)


def _double_lexical(value: int | float) -> str:
    """Return the canonical lexical form of `xsd:double` JSON-LD gives a number.

    Data Round Tripping (JSON-LD 1.1 Processing Algorithms and API, section
    8.6) rounds the mantissa to 15 digits after the decimal point, and
    writes it with one non-zero digit before the point, at least one after
    it and no trailing zeros, and the exponent without a plus sign or
    leading zeros: 2.5 is `2.5E0`, 0.1 is `1.0E-1` and 10^21 is `1.0E21`.
    The form matters under a datatype whose value is not a double, such as
    `xsd:string`: under `xsd:double` itself, Literal normalizes it. As in
    pyld, the rounding takes the largest doubles beyond the range of a
    double, so they read back as `INF`.
    """
    try:
        value = float(value)
    except OverflowError:
        # An integer beyond the range of a double, which a JavaScript reader
        # would also read as infinity.
        return "INF" if value > 0 else "-INF"
    if not math.isfinite(value):
        return _float_lexical(value)
    mantissa, exponent = f"{value:.15E}".split("E")
    mantissa = mantissa.rstrip("0")
    if mantissa.endswith("."):
        mantissa += "0"
    return f"{mantissa}E{int(exponent)}"


def _typed_literal(value: Any, datatype: str) -> Literal:
    """Return the literal for a JSON-LD value with a datatype.

    Object to RDF Conversion (JSON-LD 1.1 Processing Algorithms and API,
    section 8.2.2) turns a native value into a string before it applies the
    datatype: a boolean into `true` or `false` (step 9); a number with a
    non-zero fractional part or an absolute value of 10^21 or more, or any
    number under `xsd:double`, into the canonical form of an `xsd:double`
    (step 10, see `_double_lexical`); and any other number into an
    `xsd:integer` (step 11). The literal is built from that
    string, so its value follows the datatype: `1` under `xsd:float` is the
    float 1.0, not the integer 1.
    """
    if isinstance(value, bool):
        return Literal("true" if value else "false", datatype=datatype)
    if isinstance(value, (int, float)):
        # context.expand() gives a str, and a URIRef never equals a str.
        if URIRef(datatype) == XSD.double or number_datatype(value) == XSD.double:
            lexical = _double_lexical(value)
        else:
            lexical = str(int(value))
        return Literal(lexical, datatype=datatype)
    return Literal(value, datatype=datatype)


def _ecmascript_number(value: int | float) -> str:
    """Write a number as ECMAScript's Number::toString does (ECMA-262, 7.1.12.1).

    JSON.parse reads every number as a double. repr gives the shortest digits
    that read back to it, which Number::toString also uses.
    """
    try:
        number = float(value)
    except OverflowError:
        number = math.inf  # as JSON.parse reads it
    if not math.isfinite(number):
        # JSON has no NaN or Infinity (RFC 8259, section 6).
        raise ValueError("a number in an rdf:JSON literal must be a finite double")
    if number == 0:
        return "0"
    digits = Decimal(repr(number).removesuffix(".0"))
    return format(digits, "f" if 1e-6 <= abs(number) < 1e21 else "e")


class _JsonClose:
    __slots__ = ("bracket", "container")

    def __init__(self, bracket: str, container: Any) -> None:
        self.bracket = bracket
        self.container = container


def _json_lexical(value: Any) -> str:
    """Write a JSON value in the value space of rdf:JSON (JSON-LD 1.1, 10.2).

    Numbers take the form of ECMAScript's Number::toString, and keys are
    sorted by UTF-16 code unit, as ECMAScript compares strings and RFC 8785
    sorts them.
    """

    def pending(item: Any) -> Any:
        # On the stack, a str is JSON text, a _JsonClose closes a container
        # and anything else is a value to write.
        return json.dumps(item, ensure_ascii=False) if isinstance(item, str) else item

    # A stack, not recursion, so any depth that json.loads reads can be written.
    stack: list[Any] = [pending(value)]
    parts: list[str] = []
    open_containers: set[int] = set()  # ids of the containers being written
    while stack:
        item = stack.pop()
        if isinstance(item, str):
            parts.append(item)
        elif isinstance(item, _JsonClose):
            parts.append(item.bracket)
            open_containers.discard(id(item.container))
        elif isinstance(item, (dict, list, tuple)) and id(item) in open_containers:
            # Only a Python object passed to the parser can contain itself.
            raise ValueError("Circular reference detected")
        elif isinstance(item, (int, float)) and not isinstance(item, bool):
            parts.append(_ecmascript_number(item))
        elif isinstance(item, dict):
            members = sorted(
                item.items(),
                key=lambda kv: str(kv[0]).encode("utf-16-be", "surrogatepass"),
            )
            open_containers.add(id(item))
            stack.append(_JsonClose("}", item))
            for i, (k, v) in reversed(list(enumerate(members))):
                key = json.dumps(str(k), ensure_ascii=False)
                stack += [pending(v), ("," if i else "") + key + ":"]
            stack.append("{")
        elif isinstance(item, (list, tuple)):
            open_containers.add(id(item))
            stack.append(_JsonClose("]", item))
            for i, v in reversed(list(enumerate(item))):
                stack += [pending(v), "," if i else ""]
            stack.append("[")
        else:
            parts.append(json.dumps(item, ensure_ascii=False))
    return "".join(parts)


def _lang_literal(value: Any, lang: Any) -> Literal | None:
    """Return the literal for a string and its language, or `None` to drop it.

    A value with a language tag that is not well-formed gives no triple, per
    https://www.w3.org/TR/json-ld11-api/#object-to-rdf-conversion step 7.
    """
    if lang is not None and (not isinstance(lang, str) or not _is_valid_langtag(lang)):
        warnings.warn(
            f"Ignoring a JSON-LD value with the ill-formed language tag {lang!r}"
        )
        return None
    return Literal(value, lang=lang)


class _ContextAwareGraph(Graph):
    """Context-aware graph view used while parsing JSON-LD into a Graph sink."""

    def __init__(self, sink: Graph):
        super().__init__(store=sink.store, identifier=sink.identifier)
        assert self.store.context_aware, (
            "JSON-LD named graphs require a context-aware store."
        )
        self.context_aware = True
        self.default_union = True
        self._default_context = Graph(
            store=self.store,
            identifier=sink.identifier,
        )

    @property
    def default_context(self) -> Graph:
        return self._default_context

    def get_context(
        self,
        identifier: Optional[Union[IdentifiedNode, str]],
        quoted: bool = False,
        base: Optional[str] = None,
    ) -> Graph:
        return Graph(
            store=self.store,
            identifier=identifier,
            namespace_manager=self.namespace_manager,
            base=base,
        )


class JsonLDParser(rdflib.parser.Parser):
    def __init__(self):
        super(JsonLDParser, self).__init__()

    def parse(
        self,
        source: InputSource,
        sink: Graph,
        version: float = 1.1,
        skolemize: bool = False,
        encoding: str | None = "utf-8",
        base: str | None = None,
        context: list[dict[str, Any] | str | None] | dict[str, Any] | str | None = None,
        generalized_rdf: bool | None = False,
        extract_all_scripts: bool | None = False,
        **kwargs: Any,
    ) -> None:
        """Parse JSON-LD from a source document.

        The source document can be JSON or HTML with embedded JSON script
        elements (type attribute = `application/ld+json`). To process as HTML
        `source.content_type` must be set to "text/html" or
        `application/xhtml+xml.

        Args:
            source: InputSource with JSON-formatted data (JSON or HTML)
            sink: Graph to receive the parsed triples
            version: parse as JSON-LD version, defaults to 1.1
            skolemize: whether to skolemize blank nodes, defaults to False
            encoding: character encoding of the JSON (should be "utf-8"
            base: JSON-LD [Base IRI](https://www.w3.org/TR/json-ld/#base-iri), defaults to None
            context: JSON-LD [Context](https://www.w3.org/TR/json-ld/#the-context), defaults to None
            generalized_rdf: parse as [Generalized RDF](https://www.w3.org/TR/json-ld/#relationship-to-rdf), defaults to False
            extract_all_scripts: if source is an HTML document then extract
                script element). This is ignored if `source.system_id` contains
                a fragment identifier, in which case only the script element with
                matching id attribute is extracted.
        """
        if encoding not in ("utf-8", "utf-16"):
            warnings.warn(
                "JSON should be encoded as unicode. Given encoding was: %s" % encoding
            )

        if not base:
            base = sink.absolutize(source.getPublicId() or source.getSystemId() or "")

        context_data = context
        if not context_data and hasattr(source, "url") and hasattr(source, "links"):
            if TYPE_CHECKING:
                assert isinstance(source, URLInputSource)
            context_data = context_from_urlinputsource(source)

        try:
            version = float(version)
        except ValueError:
            version = 1.1

        # Get the optional fragment identifier
        if (_fragment_id := source.getSystemId()) is None:
            fragment_id = None
        else:
            fragment_id = URIRef(_fragment_id).fragment

        data, html_base = source_to_json(source, fragment_id, extract_all_scripts)
        if html_base is not None:
            base = URIRef(html_base, base=base)

        # Graph.parse passes a non-context-aware Graph sink to parsers. JSON-LD
        # needs a context-aware view to preserve named graphs, but Dataset would
        # additionally require a graph-aware store. Use a minimal internal view
        # that preserves the existing context-aware store contract.
        context_sink: Graph
        if not sink.context_aware:
            context_sink = _ContextAwareGraph(sink)
        else:
            context_sink = sink

        to_rdf(
            data,
            context_sink,
            base,
            context_data,
            version,
            bool(generalized_rdf),
            skolemize=skolemize,
        )


def to_rdf(
    data: Any,
    dataset: Graph,
    base: str | None = None,
    context_data: (
        list[dict[str, Any] | str | None] | dict[str, Any] | str | None
    ) = None,
    version: float | None = None,
    generalized_rdf: bool = False,
    allow_lists_of_lists: bool | None = None,
    skolemize: bool = False,
):
    # TODO: docstring w. args and return value
    context = Context(base=base, version=version)
    if context_data:
        context.load(context_data)
    parser = Parser(
        generalized_rdf=generalized_rdf,
        allow_lists_of_lists=allow_lists_of_lists,
        skolemize=skolemize,
    )
    return parser.parse(data, context, dataset)


class _KeepScoped(dict[str, Any]):
    """A map that keeps the type-scoped contexts of the node holding it.

    Expansion (section 5.1.2) reverts them for a map (step 7), but not for a
    value of an @index map, expanded with true for from map (step 13.8.3.6),
    nor for a list object that an @list term makes of an array or other value
    (steps 5.2.2 and 13.11).
    """


class Parser:
    def __init__(
        self,
        generalized_rdf: bool = False,
        allow_lists_of_lists: bool | None = None,
        skolemize: bool = False,
    ):
        self.skolemize = skolemize
        self.generalized_rdf = generalized_rdf
        self.allow_lists_of_lists = (
            allow_lists_of_lists
            if allow_lists_of_lists is not None
            else ALLOW_LISTS_OF_LISTS
        )
        self.invalid_uri_to_bnode: dict[str, BNode] = {}
        self.bnodes: dict[str, BNode] = {}

    def parse(self, data: Any, context: Context, dataset: Graph) -> Graph:
        topcontext = False
        resources: Union[dict[str, Any], list[Any]]
        if isinstance(data, list):
            resources = data
        elif isinstance(data, dict):
            local_context = data.get(CONTEXT)
            if local_context:
                # A context that does not propagate keeps the active context
                # as its previous context (Context Processing, step 3).
                context = context.subcontext(local_context)
                topcontext = True
            resources = data
            # type error: Subclass of "dict[str, Any]" and "list[Any]" cannot exist: would have incompatible method signatures
            if not isinstance(resources, list):  # type: ignore[unreachable]
                resources = [resources]

        if context.vocab:
            dataset.bind(None, context.vocab)
        for name, term in context.terms.items():
            if term.id and term.id.endswith(VOCAB_DELIMS):
                dataset.bind(name, term.id)

        if isinstance(dataset, Dataset):
            graph = dataset.default_graph
        elif dataset.context_aware:
            # type error: "Graph" has no attribute "default_context"
            graph = dataset.default_context  # type: ignore[attr-defined]
        else:
            graph = dataset

        # Expansion removes @set wrappers (step 17.2) before expand() step 8.1
        # unwraps a sole top-level @graph map into the default graph.
        default_graph = False
        if isinstance(data, dict):
            context, root, topcontext = self._unwrap_top_level_set(
                context, data, topcontext
            )
            default_graph = self._has_only_graph(context, root)
            resources = [root]
        for node in resources:
            self._add_to_graph(dataset, graph, context, node, topcontext, default_graph)

        return graph

    def _add_to_graph(
        self,
        dataset: Graph,
        graph: Graph | None,
        context: Context,
        node: Any,
        topcontext: bool = False,
        default_graph: bool = False,
        node_context: Context | None = None,
        term: Term | None = None,
        subj: IdentifiedNode | Defined | None = UNDEF,
    ) -> Optional[Node]:
        if not isinstance(node, dict):
            # type error: Return value expected
            return  # type: ignore[return-value]

        # A node object is read without the type-scoped contexts of the node
        # that holds it, but a node reference, a map whose only entry is @id,
        # keeps them (Expansion Algorithm, section 5.1.2, step 7). The
        # document's own context is processed after this step (step 9).
        if not topcontext:
            context = self._map_context(context, node_context, term, node)

        # The values of @type are read in the context before the contexts
        # they select (steps 10 and 13.4.4.4).
        type_context, context = self._node_context(context, node, topcontext)

        # A value object, even with a falsy @value such as 0, is not a node.
        if any(k in node for k in context.get_keys(VALUE)):
            return None

        # The @reverse map is read like a node object inside: without the
        # type-scoped contexts that do not propagate (step 7).
        reverse_context = context.reverted()

        if subj is UNDEF:
            id_val = context.get_id(node)

            if id_val is None:
                nested_id = self._get_nested_id(context, node)
                if nested_id is not None and len(nested_id) > 0:
                    id_val = nested_id

            if isinstance(id_val, str):
                subj = self._to_rdf_id(context, id_val)
            else:
                subj = BNode()
                if self.skolemize:
                    subj = subj.skolemize()

        for key, obj in node.items():
            if key == CONTEXT or key in context.get_keys(ID):
                continue

            if key == REV or key in context.get_keys(REV):
                for rkey, robj in obj.items():
                    self._key_to_graph(
                        dataset,
                        graph,
                        reverse_context,
                        subj,
                        rkey,
                        robj,
                        reverse=True,
                        default_graph=default_graph,
                    )
            elif key in context.get_keys(TYPE):
                self._key_to_graph(
                    dataset,
                    graph,
                    type_context,
                    subj,
                    TYPE,
                    obj,
                    default_graph=default_graph,
                )
            else:
                self._key_to_graph(
                    dataset,
                    graph,
                    context,
                    subj,
                    key,
                    obj,
                    default_graph=default_graph,
                )

        return subj

    # type error: Missing return statement
    def _get_nested_id(self, context: Context, node: dict[str, Any]) -> str | None:  # type: ignore[return]
        for key, obj in node.items():
            if context.version >= 1.1 and key in context.get_keys(NEST):
                term = context.terms.get(key)
                if term and term.id is None:
                    continue
                objs = obj if isinstance(obj, list) else [obj]
                for obj in objs:
                    if not isinstance(obj, dict):
                        continue
                    id_val = context.get_id(obj)
                    if not id_val:
                        subcontext = context.get_context_for_term(
                            context.terms.get(key)
                        )
                        id_val = self._get_nested_id(subcontext, obj)
                    if isinstance(id_val, str):
                        return id_val

    def _key_to_graph(
        self,
        dataset: Graph,
        graph: Graph | None,
        context: Context,
        subj: Node | None,
        key: str,
        obj: Any,
        reverse: bool = False,
        default_graph: bool = False,
    ) -> None:
        if isinstance(obj, list):
            obj_nodes = obj
        else:
            obj_nodes = [obj]

        term_context: Context | None = None
        list_is_explicit = False
        term = context.terms.get(key)
        if term:
            term_id = term.id
            if term_id is None and key not in (TYPE, GRAPH, SET, INCLUDED, NEST):
                return
            if LIST in term.container:
                list_ctx = context.get_context_for_term(term)
                if isinstance(obj, dict):
                    # A map reverts (step 7), while a list from an array or
                    # scalar keeps the node's scoped context.
                    list_ctx = self._map_context(list_ctx, context, term, obj)
                    list_is_explicit = True
                term_context, obj_nodes = self._to_list_nodes(list_ctx, term, obj)
            elif term.type == JSON:
                obj_nodes = [self._to_typed_json_value(obj)]
            elif isinstance(obj, dict) and not (
                context.version >= 1.1 and GRAPH in term.container
            ):
                obj_nodes = self._parse_container(context, term, obj)
        else:
            term_id = None

        if TYPE in (key, term_id):
            term = TYPE_TERM

        if GRAPH in (key, term_id):
            # A graph whose name is not an IRI or blank node is dropped
            # (JSON-LD 1.1 API, Deserialize JSON-LD to RDF, step 1.1),
            # while separately named graphs inside it still emit their quads.
            subgraph: Graph | None
            if subj is None:
                subgraph = None
            elif default_graph:
                subgraph = graph
            elif dataset.context_aware:
                # type error: "Graph" has no attribute "get_context"
                subgraph = dataset.get_context(subj)  # type: ignore[attr-defined]
            else:
                subgraph = dataset
            for onode in obj_nodes:
                self._add_to_graph(dataset, subgraph, context, onode)
            return

        if SET in (key, term_id):
            for onode in obj_nodes:
                self._add_to_graph(dataset, graph, context, onode)
            return

        if INCLUDED in (key, term_id):
            for onode in obj_nodes:
                self._add_to_graph(dataset, graph, context, onode)
            return

        if context.version >= 1.1 and key in context.get_keys(NEST):
            term = context.terms.get(key)
            if term and term.id is None:
                return
            objs = obj if isinstance(obj, list) else [obj]
            for obj in objs:
                if not isinstance(obj, dict):
                    continue
                for nkey, nobj in obj.items():
                    # NOTE: we've already captured subject
                    if nkey in context.get_keys(ID):
                        continue
                    # The nested properties belong to the same node, so they
                    # are read in its context (Expansion Algorithm, section
                    # 5.1.2, step 14.2.2).
                    self._key_to_graph(
                        dataset,
                        graph,
                        context,
                        subj,
                        nkey,
                        nobj,
                        default_graph=default_graph,
                    )
            return

        pred_uri = term.id if term else context.expand(key)
        if not pred_uri or pred_uri in KEYWORDS:
            return

        node_context = (
            term_context if list_is_explicit and term_context is not None else context
        )
        if term_context is not None:
            context = term_context
        else:
            context = context.get_context_for_term(term)

        if term and term.reverse:
            reverse = not reverse

        pred: IdentifiedNode
        bid = self._get_bnodeid(pred_uri)
        if bid:
            if not self.generalized_rdf:
                return
            pred = self._to_bnode(bid)
        else:
            pred = URIRef(pred_uri)

        def expand_values(items: list[Any]) -> list[tuple[Any, Context, Context]]:
            values_out: list[tuple[Any, Context, Context]] = []
            for obj_node in items:
                if isinstance(obj_node, dict):
                    map_ctx = self._map_context(context, node_context, term, obj_node)
                    set_ctx, unwrapped = self._set_value(map_ctx, obj_node)
                    if unwrapped is not obj_node:
                        values_out += [
                            (o, c, c)
                            for c, o in self._expand_array_items(
                                set_ctx, term, [unwrapped]
                            )
                        ]
                    else:
                        values_out.append((obj_node, context, node_context))
                else:
                    values_out += [
                        (o, c, node_context if c is context else c)
                        for c, o in self._expand_array_items(context, term, [obj_node])
                    ]
            return values_out

        if (
            term
            and context.version >= 1.1
            and GRAPH in term.container
            and (ID in term.container or INDEX in term.container)
            and isinstance(obj, dict)
        ):
            # Expansion step 13.8.3.6 expands each map value before step
            # 13.8.3.7.1 wraps non-graph objects and step 13.8.3.7.4 adds @id.
            for k, values in obj.items():
                for o, item_ctx, item_node_ctx in expand_values(
                    values if isinstance(values, list) else [values]
                ):
                    if self._expands_to_null(item_ctx, o):
                        continue
                    is_graph, has_id = self._graph_object_info(item_ctx, o)
                    gobj = o if is_graph else {GRAPH: o}
                    graph_id: IdentifiedNode | Defined | None = UNDEF
                    if (
                        ID in term.container
                        and k not in context.get_keys(NONE)
                        and not has_id
                    ):
                        graph_id = self._to_rdf_id(context, k)
                    if subj is None or graph is None:
                        self._add_to_graph(
                            dataset,
                            graph,
                            item_ctx,
                            gobj,
                            node_context=item_node_ctx,
                            term=term,
                            subj=graph_id,
                        )
                        continue
                    graph_node = self._add_to_graph(
                        dataset,
                        graph,
                        item_ctx,
                        gobj,
                        node_context=item_node_ctx,
                        term=term,
                        subj=graph_id,
                    )
                    if graph_node is None:
                        continue
                    if reverse:
                        graph.add((graph_node, pred, subj))
                    else:
                        graph.add((subj, pred, graph_node))
            return

        obj_values = expand_values(obj_nodes)

        if (
            term
            and context.version >= 1.1
            and GRAPH in term.container
            and ID not in term.container
            and INDEX not in term.container
        ):
            # Expansion step 13.12 makes each value a graph object, even
            # one that already is.
            obj_values = [
                ({GRAPH: o}, c, nc)
                for o, c, nc in obj_values
                if not self._expands_to_null(c, o)
            ]

        for obj_node, obj_context, obj_node_context in obj_values:
            if subj is None or graph is None:
                self._add_nested_nodes(dataset, graph, obj_context, term, obj_node)
                continue
            obj = self._to_object(
                dataset,
                graph,
                obj_context,
                term,
                obj_node,
                node_context=obj_node_context,
            )
            if obj is None:
                continue
            if reverse:
                graph.add((obj, pred, subj))
            else:
                graph.add((subj, pred, obj))

    def _add_nested_nodes(
        self,
        dataset: Graph,
        graph: Graph | None,
        context: Context,
        term: Term | None,
        node: Any,
    ) -> None:
        """Add the triples of the nodes in a value of a dropped subject or graph.

        Node map generation still flattens nested nodes and separately named
        graphs in the value, lists included; only triples belonging to the
        dropped subject or graph, and its lists, are omitted (JSON-LD 1.1 API,
        sections 7.2 and 8.1).
        """
        list_value = self._list_value(context, node)
        if list_value is not None:
            list_context, members = list_value
            member_list = members if isinstance(members, list) else [members]
            for item_context, member in self._expand_array_items(
                list_context, term, member_list
            ):
                self._add_nested_nodes(dataset, graph, item_context, term, member)
        elif isinstance(node, dict):
            local_context = self._local_context(context, node)
            if not (
                local_context.get_language(node)
                or any(k in node for k in local_context.get_keys(VALUE))
            ):
                self._add_to_graph(dataset, graph, context, node)

    def _parse_container(
        self, context: Context, term: Term, obj: dict[str, Any]
    ) -> list[Any]:
        obj_nodes: list[Any]
        if LANG in term.container:
            obj_nodes = []
            for lang, values in obj.items():
                if not isinstance(values, list):
                    values = [values]
                # A string under @none is a value object without a language,
                # so neither the default language nor term coercion applies.
                language = None if lang in context.get_keys(NONE) else lang
                for v in values:
                    if v is None:
                        continue
                    if not isinstance(v, str):
                        raise INVALID_LANGUAGE_MAP_VALUE
                    obj_nodes.append((v, language))
            return obj_nodes

        v11 = context.version >= 1.1

        if v11 and ID in term.container:
            return [
                (
                    dict({ID: k}, **o)
                    if isinstance(o, dict) and k not in context.get_keys(NONE)
                    else o
                )
                for k, values in obj.items()
                for o in (values if isinstance(values, list) else [values])
            ]

        elif v11 and TYPE in term.container:
            return [
                (
                    self._add_type(
                        context,
                        (
                            {ID: context.expand(o) if term.type == VOCAB else o}
                            if isinstance(o, str)
                            else o
                        ),
                        k,
                    )
                    if isinstance(o, (dict, str)) and k not in context.get_keys(NONE)
                    else o
                )
                for k, values in obj.items()
                for o in (values if isinstance(values, list) else [values])
            ]

        elif INDEX in term.container:
            obj_nodes = []
            for key, nodes in obj.items():
                if not isinstance(nodes, list):
                    nodes = [nodes]
                for node in nodes:
                    if v11 and term.index and key not in context.get_keys(NONE):
                        if not isinstance(node, dict):
                            node = {ID: node}
                        values = node.get(term.index, [])
                        if not isinstance(values, list):
                            values = [values]
                        values.append(key)
                        node[term.index] = values
                    obj_nodes.append(
                        _KeepScoped(node) if isinstance(node, dict) else node
                    )
            return obj_nodes

        return [obj]

    @staticmethod
    def _local_context(context: Context, obj: dict[str, Any]) -> Context:
        """Return ``context`` with the ``@context`` of ``obj`` applied (step 9)."""
        if CONTEXT not in obj:
            return context
        if obj[CONTEXT]:
            return context.subcontext(obj[CONTEXT])
        return Context(base=context.doc_base, version=context.version)

    @classmethod
    def _node_context(
        cls,
        context: Context,
        node: dict[str, Any],
        topcontext: bool = False,
    ) -> tuple[Context, Context]:
        local_ctx = context if topcontext else cls._local_context(context, node)
        return local_ctx, local_ctx.get_context_for_type(node)

    @classmethod
    def _object_context(cls, context: Context, obj: dict[str, Any]) -> Context:
        return cls._node_context(context, obj)[1]

    @classmethod
    def _expands_to_null(cls, context: Context, obj: Any) -> bool:
        """Whether expansion turns ``obj`` into null (Expansion steps 15.3, 18)."""
        if not isinstance(obj, dict):
            return obj is None
        local_ctx, context = cls._node_context(context, obj)
        # Step 13.3 drops a key that is neither a keyword nor expands to an IRI;
        # steps 13.4.6.1 and 13.4.9.1 drop @included and @direction in JSON-LD 1.0.
        keys: set[str] = set()
        for k, v in obj.items():
            if k == CONTEXT:
                continue
            if context.version < 1.1 and (
                k in context.get_keys(INCLUDED) or k in context.get_keys(DIRECTION)
            ):
                continue
            expanded = (
                k if k in NODE_KEYS or k in (INDEX, DIRECTION) else context.expand(k)
            )
            if not expanded:
                continue
            if context.version < 1.1 and expanded in (INCLUDED, DIRECTION):
                continue
            term = context.terms.get(k)
            if (
                expanded not in (VALUE, LANG, INDEX, DIRECTION)
                and v is None
                and not (term and term.type == JSON)
            ):
                continue
            keys.add(k)
        if keys & set(context.get_keys(VALUE)):
            value = context.get_value(obj)
            return local_ctx.get_type(obj) not in local_ctx.get_keys(JSON) and (
                value is None or value == []
            )
        if keys & set(context.get_keys(SET)):
            return cls._expands_to_null(context, context.get_set(obj))
        return bool(keys) and keys <= set(context.get_keys(LANG))

    @staticmethod
    def _add_type(context: Context, o: dict[str, Any], k: str) -> dict[str, Any]:
        otype = context.get_type(o) or []
        if otype and not isinstance(otype, list):
            otype = [otype]
        otype.append(k)
        o[TYPE] = otype
        return o

    @classmethod
    def _inspect_graph_node(
        cls,
        context: Context,
        node: dict[str, Any],
        allowed: tuple[str, ...],
        in_reverse: bool = False,
    ) -> tuple[bool, bool, bool, Any]:
        has_graph = False
        has_id = False
        set_val: Any = UNDEF
        disallowed_keywords = (
            ID,
            TYPE,
            INDEX,
            LANG,
            VALUE,
            LIST,
            SET,
            *((INCLUDED, DIRECTION) if context.version >= 1.1 else ()),
        )
        for key, value in node.items():
            if key == CONTEXT:
                continue
            if key in context.get_keys(GRAPH):
                if GRAPH not in allowed:
                    return False, False, False, UNDEF
                has_graph = True
                continue
            if key in context.get_keys(SET):
                if SET not in allowed or set_val is not UNDEF:
                    return False, False, False, UNDEF
                set_val = value
                continue
            if context.version >= 1.1 and key in context.get_keys(NEST):
                # Nested entries become entries of the node itself (step 14).
                if in_reverse:
                    return False, False, False, UNDEF
                values = value if isinstance(value, list) else [value]
                for v in values:
                    if not isinstance(v, dict):
                        return False, False, False, UNDEF
                    ok, nested_graph, nested_id, nested_set = cls._inspect_graph_node(
                        context, v, allowed
                    )
                    if not ok:
                        return False, False, False, UNDEF
                    has_graph = has_graph or nested_graph
                    has_id = has_id or nested_id
                    if nested_set is not UNDEF:
                        if set_val is not UNDEF:
                            return False, False, False, UNDEF
                        set_val = nested_set
                continue
            if key in context.get_keys(REV):
                # @reverse adds an entry only for what its value keeps (step
                # 13.4.13).
                if in_reverse or not isinstance(value, dict):
                    return False, False, False, UNDEF
                ok, _, _, _ = cls._inspect_graph_node(
                    context, value, (), in_reverse=True
                )
                if not ok:
                    return False, False, False, UNDEF
                continue
            if key in context.get_keys(ID):
                if ID not in allowed:
                    return False, False, False, UNDEF
                has_id = True
                continue
            if any(key in context.get_keys(kw) for kw in allowed):
                continue
            if any(key in context.get_keys(kw) for kw in disallowed_keywords):
                return False, False, False, UNDEF
            if context.version < 1.1 and (
                key in context.get_keys(INCLUDED) or key in context.get_keys(DIRECTION)
            ):
                continue
            # Expansion drops a key that is neither a keyword nor expands to
            # an IRI (step 13.3); drop it before reading its value.
            if not context.expand(key):
                continue
            term = context.terms.get(key)
            # Expansion drops a null value (step 13.10), read with the term's
            # property-scoped context (steps 3 and 8); the value of a @json
            # term is a JSON literal as it is (steps 13.6, 15.2).
            if not (term and term.type == JSON) and cls._expands_to_null(
                context.get_context_for_term(term), value
            ):
                continue
            return False, False, False, UNDEF
        return True, has_graph, has_id, set_val

    @classmethod
    def _unwrap_top_level_set(
        cls,
        context: Context,
        node: dict[str, Any],
        topcontext: bool,
    ) -> tuple[Context, dict[str, Any], bool]:
        while True:
            if not topcontext and CONTEXT in node:
                context = cls._local_context(context, node)
                topcontext = True
            only_allowed, _, _, set_val = cls._inspect_graph_node(
                context, node, (SET, INDEX)
            )
            if not only_allowed or not isinstance(set_val, dict):
                return context, node, topcontext
            node = set_val
            topcontext = False

    @classmethod
    def _graph_object_info(cls, context: Context, obj: Any) -> tuple[bool, bool]:
        if not isinstance(obj, dict):
            return False, False
        local_ctx = cls._local_context(context.reverted(), obj)
        only_allowed, has_graph, has_id, _ = cls._inspect_graph_node(
            local_ctx, obj, (GRAPH, ID, INDEX)
        )
        if only_allowed and has_graph:
            return True, has_id
        return False, False

    @classmethod
    def _has_only_graph(cls, context: Context, node: dict[str, Any]) -> bool:
        """Whether expanding ``node`` leaves only its ``@graph`` entry
        (JsonLdProcessor expand() step 8.1)."""
        only_allowed, has_graph, _, _ = cls._inspect_graph_node(context, node, (GRAPH,))
        return only_allowed and has_graph

    def _to_object(
        self,
        dataset: Graph,
        graph: Graph,
        context: Context,
        term: Term | None,
        node: Any,
        inlist: bool = False,
        node_context: Context | None = None,
    ) -> Optional[Node]:
        # context has the scoped context of term applied; node_context is the
        # context of the node that holds term.
        if isinstance(node, tuple):
            value, lang = node
            return _lang_literal(value, lang)

        coerced = False  # a value of a term with a type mapping
        value_context = (
            self._map_context(context, node_context, term, node)
            if isinstance(node, dict)
            else context
        )
        list_value = self._list_value(value_context, node)
        if list_value is not None:
            if inlist and not self.allow_lists_of_lists:
                return None
            list_context, node_list = list_value
            item_node_context = node_context if isinstance(node, list) else list_context
            return self._add_list(
                dataset,
                graph,
                list_context,
                term,
                node_list,
                node_context=item_node_context,
            )

        if not isinstance(node, dict):  # expand compacted value
            if term and term.type == JSON:
                node = self._to_typed_json_value(node)
            elif node is None:
                # type error: Return value expected
                return  # type: ignore[return-value]
            elif term and term.type == ID and isinstance(node, str):
                # Expand the string only once: _to_rdf_id resolves it.
                return self._to_rdf_id(context, node)
            elif term and term.type == VOCAB and isinstance(node, str):
                return self._to_rdf_id(context, node, use_vocab=True)
            elif term and term.type and term.type not in (ID, VOCAB, NONE):
                node = {TYPE: term.type, VALUE: node}
                coerced = True
            else:
                if node is None:
                    # type error: Return value expected
                    return  # type: ignore[return-value]
                if isinstance(node, (int, float)) and not isinstance(node, bool):
                    return _number_literal(node)
                if isinstance(node, bool):  # Value Expansion step 5: strings only
                    return Literal(node)

                if term and not term.type and term.language is not UNDEF:
                    lang = term.language
                else:
                    lang = context.language
                return _lang_literal(node, lang)

        local_ctx, value_ctx = self._node_context(value_context, node)
        lang = value_ctx.get_language(node)
        datatype = local_ctx.get_type(node) if lang is None else None
        value = value_ctx.get_value(node)
        if isinstance(datatype, str) and datatype in local_ctx.get_keys(JSON):
            node = self._to_typed_json_value(value)
            datatype = node[TYPE]
            value = node[VALUE]

        if lang is not None or any(k in node for k in value_ctx.get_keys(VALUE)):
            if value is None:
                return None
            # pyld reads an empty array of types as no @type.
            if datatype not in (None, []):
                # A value's @type is a string (JSON-LD 1.1 API, Expansion
                # Algorithm, step 13.4.4.1) that expands against @vocab, else
                # against the base (step 13.4.4.4). IRI Expansion returns a
                # keyword as is, and a string of its form or a term defined as
                # null as null, which leaves the value without a datatype
                # (section 5.2.2, steps 1, 2, 5, 7 and 8). A datatype that is
                # not an absolute IRI, keywords and arrays of strings included,
                # is an error (step 15.5); @json was handled above. A term's
                # type mapping expands without the base (Create Term
                # Definition, step 12.2), so a coerced value is not resolved here.
                if not isinstance(datatype, str) or datatype in KEYWORDS:
                    raise INVALID_TYPED_VALUE
                if local_ctx.version >= 1.1 and _KEYWORD_FORM.fullmatch(datatype):
                    datatype = None
                else:
                    iri = local_ctx.expand(datatype)
                    if not (iri or coerced or datatype in local_ctx.terms):
                        iri = local_ctx.resolve_iri(datatype)
                    datatype = iri
                if datatype is not None and not _SCHEME.match(datatype):
                    raise INVALID_TYPED_VALUE
            if lang is not None:
                return _lang_literal(value, lang)
            elif datatype:
                return _typed_literal(value, datatype)
            elif isinstance(value, (int, float)) and not isinstance(value, bool):
                return _number_literal(value)
            else:
                return Literal(value)
        else:
            return self._add_to_graph(
                dataset, graph, context, node, node_context=node_context, term=term
            )

    @staticmethod
    def _map_context(
        context: Context,
        node_context: Context | None,
        term: Term | None,
        node: dict[str, Any],
    ) -> Context:
        check_ctx = node_context if node_context is not None else context
        if (
            isinstance(node, _KeepScoped)
            or any(k in node for k in check_ctx.get_keys(VALUE))
            or (len(node) == 1 and next(iter(node)) in check_ctx.get_keys(ID))
        ):
            return context
        if node_context is None:
            return context.reverted()
        reverted = node_context.reverted()
        if reverted is node_context:
            return context
        return reverted.get_context_for_term(term)

    @staticmethod
    def _is_keyword(context: Context, value: str) -> bool:
        return value in KEYWORDS or (
            context.version >= 1.1 and _KEYWORD_FORM.fullmatch(value) is not None
        )

    def _to_rdf_id(
        self, context: Context, id_val: str, use_vocab: bool = False
    ) -> IdentifiedNode | None:
        # IRI expansion returns a keyword as is, also for a term that is an
        # alias of one, and in 1.1 drops a string of its form (JSON-LD 1.1 API,
        # section 5.2.2, steps 1, 2 and 4). None of these is an IRI, so the
        # node gives no triple.
        if self._is_keyword(context, id_val):
            return None
        if use_vocab:
            if id_val in context.terms:
                # Step 5: a null-mapped term expands to null and does not fall
                # back to @vocab or @base.
                term_id = context.terms[id_val].id
                if term_id is None:
                    return None
                uri = term_id
            else:
                expanded = context.expand(id_val)
                uri = expanded if expanded is not None else context.resolve(id_val)
        else:
            # A compact IRI whose prefix is a blank node identifier expands to one.
            uri = context.resolve(id_val)
        bid = self._get_bnodeid(uri)
        if bid:
            return self._to_bnode(bid)
        else:
            if self._is_keyword(context, uri) or " " in uri:
                return None
            if not self.generalized_rdf and ":" not in uri:
                return None
            node: IdentifiedNode = URIRef(uri)
            if not str(node):
                if id_val not in self.invalid_uri_to_bnode:
                    self.invalid_uri_to_bnode[id_val] = BNode(secrets.token_urlsafe(20))
                node = self.invalid_uri_to_bnode[id_val]
            return node

    def _to_bnode(self, bid: str) -> IdentifiedNode:
        if self.skolemize:
            # Skolem IRIs keep the label, as in the N-Triples family of parsers.
            return BNode(bid).skolemize()
        # Otherwise a label only has meaning inside the document that uses it.
        if bid not in self.bnodes:
            self.bnodes[bid] = BNode()
        return self.bnodes[bid]

    def _get_bnodeid(self, ref: str) -> str | None:
        if not ref.startswith("_:"):
            # type error: Return value expected
            return  # type: ignore[return-value]
        bid = ref.split("_:", 1)[-1]
        return bid or None

    def _add_list(
        self,
        dataset: Graph,
        graph: Graph,
        context: Context,
        term: Term | None,
        node_list: Any,
        node_context: Context | None = None,
    ) -> IdentifiedNode:
        if not isinstance(node_list, list):
            node_list = [node_list]

        first_subj: Union[URIRef, BNode] = BNode()
        if self.skolemize and isinstance(first_subj, BNode):
            first_subj = first_subj.skolemize()

        rest: Union[URIRef, BNode, None]
        subj, rest = first_subj, None
        item_node_context = context if node_context is None else node_context

        for item_context, node in self._expand_array_items(context, term, node_list):
            # A member that expansion drops (5.1.2, step 5.2.3) gets no list
            # cell; nor does a list in a list when lists of lists are not allowed.
            if self._expands_to_null(item_context, node) or (
                not self.allow_lists_of_lists
                and self._list_value(item_context, node) is not None
            ):
                continue

            obj = self._to_object(
                dataset,
                graph,
                item_context,
                term,
                node,
                inlist=True,
                node_context=(
                    item_node_context if item_context is context else item_context
                ),
            )

            if rest:
                # type error: Statement is unreachable
                graph.add((subj, RDF.rest, rest))
                subj = rest

            # A member that gives no RDF term keeps its cell (8.3.2, step 3.3).
            if obj is not None:
                graph.add((subj, RDF.first, obj))
            rest = BNode()
            if self.skolemize and isinstance(rest, BNode):
                rest = rest.skolemize()

        if rest:
            graph.add((subj, RDF.rest, RDF.nil))
            return first_subj
        else:
            return RDF.nil

    @classmethod
    def _expand_array_items(
        cls, context: Context, term: Term | None, items: Iterable[Any]
    ) -> list[tuple[Context, Any]]:
        # Expansion (5.1.2) turns a set object into its value, even null (step
        # 17.2). An array item is a list under an @list term (step 5.2.2);
        # otherwise its items join the array (step 5.2.3).
        expanded: list[tuple[Context, Any]] = []
        for item in items:
            item_context, item = cls._set_value(context, item)
            if not isinstance(item, list) or (term and LIST in term.container):
                expanded.append((item_context, item))
            else:
                expanded += cls._expand_array_items(item_context, term, item)
        return expanded

    @staticmethod
    def _to_typed_json_value(value: Any) -> dict[str, str]:
        return {
            TYPE: RDF.JSON,
            VALUE: _json_lexical(value),
        }

    def _to_list_nodes(
        self, context: Context, term: Term, obj: Any
    ) -> tuple[Context, list[Any]]:
        # Expansion (5.1.2) expands the value first, ignores it if that gives
        # null (step 13.10), and makes a list of it unless it is one (13.11).
        if term.type == JSON:
            obj = self._to_typed_json_value(obj)
        else:
            context, obj = self._set_value(context, obj)
            if self._expands_to_null(context, obj):
                return context, []
            if isinstance(obj, dict):
                list_value = self._list_value(context, obj)
                if list_value is not None:
                    context, obj = list_value
        return context, [obj if isinstance(obj, list) else [obj]]

    @classmethod
    def _list_value(cls, context: Context, obj: Any) -> tuple[Context, Any] | None:
        if isinstance(obj, list):
            return context, obj
        if isinstance(obj, dict):
            local_context = cls._object_context(context, obj)
            if any(k in obj for k in local_context.get_keys(LIST)):
                return cls._set_value(local_context, local_context.get_list(obj))
        return None

    @classmethod
    def _set_value(cls, context: Context, obj: Any) -> tuple[Context, Any]:
        while isinstance(obj, dict):
            local_context = cls._object_context(context, obj)
            if not any(k in obj for k in local_context.get_keys(SET)):
                break
            context = local_context
            obj = local_context.get_set(obj)
        return context, obj
