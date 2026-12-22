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
from json.encoder import encode_basestring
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

from ..shared.jsonld.context import _KEYWORD_FORM, NODE_KEYS, UNDEF, Context, Term
from ..shared.jsonld.errors import JSONLDException
from ..shared.jsonld.keys import (
    BASE,
    CONTAINER,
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

# JSON-LD 1.0 reserves only its actual keywords.
_KEYWORDS_1_0 = {
    BASE,
    CONTAINER,
    CONTEXT,
    GRAPH,
    ID,
    INDEX,
    LANG,
    LIST,
    REV,
    SET,
    TYPE,
    VALUE,
    VOCAB,
}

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
    text = repr(number).removesuffix(".0")
    if "e" not in text:
        return text
    digits = Decimal(text)
    return format(digits, "f" if 1e-6 <= abs(number) < 1e21 else "e")


class _JsonClose:
    __slots__ = ("bracket", "container")

    def __init__(self, bracket: str, container: Any) -> None:
        self.bracket = bracket
        self.container = container


def _json_key(key: Any) -> str:
    """Convert a Python dict key to its JSON member name like ``json.dumps``."""
    if isinstance(key, str):
        return key
    if key is None:
        return "null"
    if isinstance(key, bool):
        return "true" if key else "false"
    if isinstance(key, (int, float)):
        return json.dumps(key)
    raise TypeError(
        f"keys must be str, int, float, bool or None, not {type(key).__name__}"
    )


def _json_lexical(value: Any) -> str:
    """Write a JSON value in the value space of rdf:JSON (JSON-LD 1.1, 10.2).

    Numbers take the form of ECMAScript's Number::toString, and keys are
    sorted by UTF-16 code unit, as ECMAScript compares strings and RFC 8785
    sorts them.
    """

    encoder = json.JSONEncoder(ensure_ascii=False, separators=(",", ":"))

    def plain(item: Any) -> bool:
        return (
            item is None
            or type(item) in (str, bool)
            or (type(item) is int and -(2**53) <= item <= 2**53)
        )

    def pending(item: Any) -> Any:
        # Strings on the stack contain JSON text, including punctuation.
        if isinstance(item, str):
            return encode_basestring(item)
        if item is None:
            return "null"
        if item is True:
            return "true"
        if item is False:
            return "false"
        if type(item) is int and -(2**53) <= item <= 2**53:
            return str(item)
        if isinstance(item, (int, float)):
            return _ecmascript_number(item)
        return item

    # A stack, not recursion, so any depth that json.loads reads can be written.
    stack: list[Any] = [pending(value)]
    parts: list[str] = []
    open_containers: set[int] = set()
    while stack:
        item = stack.pop()
        if isinstance(item, str):
            parts.append(item)
        elif isinstance(item, _JsonClose):
            parts.append(item.bracket)
            open_containers.remove(id(item.container))
        elif isinstance(item, (dict, list, tuple)) and id(item) in open_containers:
            raise ValueError("Circular reference detected")
        elif isinstance(item, dict):
            members = sorted(
                ((_json_key(k), v) for k, v in item.items()),
                key=lambda kv: kv[0].encode("utf-16-be", "surrogatepass"),
            )
            open_containers.add(id(item))
            stack.append(_JsonClose("}", item))
            for i in range(len(members) - 1, -1, -1):
                k, v = members[i]
                stack.extend(
                    (pending(v), ("," if i else "") + encode_basestring(k) + ":")
                )
            parts.append("{")
        elif isinstance(item, (list, tuple)):
            # Encode a flat array in bulk when every value already has its
            # canonical spelling. Larger integers may need binary64 rounding.
            if all(map(plain, item)):
                parts.append(encoder.encode(item))
                continue
            open_containers.add(id(item))
            stack.append(_JsonClose("]", item))
            for i in range(len(item) - 1, -1, -1):
                stack.extend((pending(item[i]), "," if i else ""))
            parts.append("[")
        else:
            parts.append(encoder.encode(item))
    text = "".join(parts)
    # JSON.stringify escapes lone surrogate code units. A direct Python
    # input can contain these even when the JSON reader rejects them.
    if not text.isascii():
        return text.encode("utf-8", "backslashreplace").decode("utf-8")
    return text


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
        root_nested_contexts: dict[tuple[Context, str], Context] | None = None
        if isinstance(data, dict):
            root_nested_contexts = {}
            context, root, topcontext = self._unwrap_top_level_set(
                context, data, topcontext, root_nested_contexts
            )
            default_graph = self._has_only_graph(context, root, root_nested_contexts)
            resources = [root]
        for node in resources:
            self._add_to_graph(
                dataset,
                graph,
                context,
                node,
                topcontext,
                default_graph,
                nested_contexts=root_nested_contexts,
            )

        return graph

    def _add_to_graph(
        self,
        dataset: Graph,
        graph: Graph | None,
        context: Context,
        node: Any,
        topcontext: bool = False,
        default_graph: bool = False,
        subj: IdentifiedNode | None = None,
        nested_contexts: dict[tuple[Context, str], Context] | None = None,
        node_context: Context | None = None,
        term: Term | None = None,
    ) -> Optional[Node]:
        if not isinstance(node, dict):
            # type error: Return value expected
            return  # type: ignore[return-value]

        # A node object is read without the type-scoped contexts of the node
        # that holds it, but a node reference, a map whose only entry is @id,
        # keeps them (Expansion Algorithm, section 5.1.2, step 7). The
        # document's own context is processed after this step (step 9), and the
        # values of @type are read before the contexts they select (step 10).
        type_context, context = self._node_context(
            context, node, topcontext, node_context=node_context, term=term
        )

        # A value object, even with a falsy @value such as 0, is not a node.
        if any(k in node for k in context.get_keys(VALUE)):
            return None

        # The @reverse map is read like a node object inside: without the
        # type-scoped contexts that do not propagate (step 7).
        reverse_context = context.reverted()

        # The ID search and property expansion visit the same @nest terms.
        # Reuse their scoped contexts only within this node.
        if nested_contexts is None:
            nested_contexts = {}
        if subj is None:
            id_context = context
            id_val = context.get_id(node)

            if id_val is None:
                nested_id = self._get_nested_id(context, node, nested_contexts)
                if nested_id is not None:
                    id_context, id_val = nested_id

            if isinstance(id_val, str):
                subj = self._to_rdf_id(id_context, id_val)
            else:
                subj = BNode()
                if self.skolemize:
                    subj = subj.skolemize()

        self._add_node_properties(
            dataset,
            graph,
            context,
            type_context,
            reverse_context,
            subj,
            node,
            nested_contexts,
            default_graph=default_graph,
        )
        return subj

    def _add_graph_object(
        self,
        dataset: Graph,
        graph: Graph | None,
        context: Context,
        node: Any,
        subj: IdentifiedNode | None = None,
        node_context: Context | None = None,
        term: Term | None = None,
    ) -> IdentifiedNode:
        if subj is None:
            subj = BNode()
            if self.skolemize:
                subj = subj.skolemize()
        if dataset.context_aware:
            # type error: "Graph" has no attribute "get_context"
            subgraph: Graph | None = dataset.get_context(subj)  # type: ignore[attr-defined]
        else:
            subgraph = graph
        self._add_to_graph(
            dataset, subgraph, context, node, node_context=node_context, term=term
        )
        return subj

    def _add_node_properties(
        self,
        dataset: Graph,
        graph: Graph | None,
        context: Context,
        type_context: Context,
        reverse_context: Context,
        subj: Node | None,
        node: dict[str, Any],
        nested_contexts: dict[tuple[Context, str], Context],
        default_graph: bool = False,
    ) -> None:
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
                        nested_contexts,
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
                    nested_contexts,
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
                    nested_contexts,
                    default_graph=default_graph,
                    type_context=type_context,
                )

    def _get_nested_id(
        self,
        context: Context,
        node: dict[str, Any],
        nested_contexts: dict[tuple[Context, str], Context],
    ) -> tuple[Context, str] | None:
        for key, obj in node.items():
            if context.version >= 1.1 and key in context.get_keys(NEST):
                term = context.terms.get(key)
                if term and term.id is None:
                    continue
                subcontext = nested_contexts.get((context, key))
                if subcontext is None:
                    subcontext = context.get_context_for_term(term)
                    nested_contexts[context, key] = subcontext
                objs = obj if isinstance(obj, list) else [obj]
                for obj in objs:
                    if not isinstance(obj, dict):
                        continue
                    id_val = subcontext.get_id(obj)
                    if isinstance(id_val, str):
                        return subcontext, id_val
                    nested_id = self._get_nested_id(subcontext, obj, nested_contexts)
                    if nested_id is not None:
                        return nested_id
        return None

    def _key_to_graph(
        self,
        dataset: Graph,
        graph: Graph | None,
        context: Context,
        subj: Node | None,
        key: str,
        obj: Any,
        nested_contexts: dict[tuple[Context, str], Context],
        reverse: bool = False,
        default_graph: bool = False,
        type_context: Context | None = None,
    ) -> None:
        if isinstance(obj, list):
            obj_nodes = obj
        else:
            obj_nodes = [obj]

        node_context = context
        term_context: Context | None = None
        term_node_context: Context | None = None
        term = context.terms.get(key)
        if term:
            term_id = term.id
            if term_id is None and key not in (TYPE, GRAPH, SET, INCLUDED, NEST):
                return
            if LIST in term.container:
                term_context, term_node_context, obj_nodes = self._to_list_nodes(
                    context.get_context_for_term(term), node_context, term, obj
                )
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
            # JSON-LD 1.1 Expansion step 14: a @nest value is expanded in the
            # active context of its containing node, with the nesting term's
            # property-scoped context layered on top if it has one. The
            # containing node's type-scoped context is already active here;
            # get_context_for_term applies the nesting term's scoped context.
            subcontext = nested_contexts.get((context, key))
            if subcontext is None:
                subcontext = context.get_context_for_term(term)
            nest_type_context = (
                type_context
                if subcontext is context and type_context is not None
                else subcontext
            )
            nest_reverse_context = subcontext.reverted()
            objs = obj if isinstance(obj, list) else [obj]
            for obj in objs:
                if not isinstance(obj, dict):
                    continue
                self._add_node_properties(
                    dataset,
                    graph,
                    subcontext,
                    nest_type_context,
                    nest_reverse_context,
                    subj,
                    obj,
                    nested_contexts,
                    default_graph=default_graph,
                )
            return

        pred_uri = term.id if term else context.expand(key)

        # An @list term's scoped context is already built above.
        if term_context is not None:
            context = term_context
            node_context = (
                term_node_context if term_node_context is not None else term_context
            )
        else:
            context = context.get_context_for_term(term)

        if not pred_uri or pred_uri in KEYWORDS:
            return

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
                for item_ctx, item_node_ctx, o in self._expand_array_items(
                    context,
                    term,
                    values if isinstance(values, list) else [values],
                    node_context=node_context,
                ):
                    if self._expands_to_null(
                        item_ctx, o, node_context=item_node_ctx, term=term
                    ):
                        continue
                    is_graph, has_id = self._graph_object_info(item_ctx, o)
                    graph_id: IdentifiedNode | None = None
                    if (
                        ID in term.container
                        and k not in context.get_keys(NONE)
                        and not has_id
                    ):
                        graph_id = self._to_rdf_id(context, k)
                        if graph_id is None:
                            continue
                    if is_graph:
                        graph_node = self._add_to_graph(
                            dataset,
                            graph,
                            item_ctx,
                            o,
                            subj=graph_id,
                            node_context=item_node_ctx,
                            term=term,
                        )
                    else:
                        graph_node = self._add_graph_object(
                            dataset,
                            graph,
                            item_ctx,
                            o,
                            subj=graph_id,
                            node_context=item_node_ctx,
                            term=term,
                        )
                    if graph_node is None or subj is None or graph is None:
                        continue
                    if reverse:
                        graph.add((graph_node, pred, subj))
                    else:
                        graph.add((subj, pred, graph_node))
            return

        obj_items = self._expand_array_items(
            context, term, obj_nodes, node_context=node_context
        )

        if (
            term
            and context.version >= 1.1
            and GRAPH in term.container
            and ID not in term.container
            and INDEX not in term.container
        ):
            # Expansion step 13.12 makes each value a graph object, even
            # one that already is. Expand the value directly inside its new
            # graph so its context (such as a non-propagating type-scoped
            # context) is not reset on a synthetic wrapper object.
            for item_ctx, item_node_ctx, o in obj_items:
                if self._expands_to_null(
                    item_ctx, o, node_context=item_node_ctx, term=term
                ):
                    continue
                graph_node = self._add_graph_object(
                    dataset,
                    graph,
                    item_ctx,
                    o,
                    node_context=item_node_ctx,
                    term=term,
                )
                if subj is None or graph is None:
                    continue
                if reverse:
                    graph.add((graph_node, pred, subj))
                else:
                    graph.add((subj, pred, graph_node))
            return

        for item_context, item_node_context, obj_node in obj_items:
            if subj is None or graph is None:
                self._add_nested_nodes(
                    dataset,
                    graph,
                    item_context,
                    term,
                    obj_node,
                    node_context=item_node_context,
                )
                continue
            obj = self._to_object(
                dataset,
                graph,
                item_context,
                term,
                obj_node,
                node_context=item_node_context,
            )
            if obj is None:
                continue
            if reverse:
                graph.add((obj, pred, subj))
            else:
                graph.add((subj, pred, obj))

    @staticmethod
    def _is_vocab_keyword(context: Context, term: Term, value: Any) -> bool:
        if term.type != VOCAB or not isinstance(value, str):
            return False
        if context.version < 1.1:
            return value in _KEYWORDS_1_0
        return _KEYWORD_FORM.fullmatch(value) is not None

    def _add_nested_nodes(
        self,
        dataset: Graph,
        graph: Graph | None,
        context: Context,
        term: Term | None,
        node: Any,
        node_context: Context | None = None,
    ) -> None:
        """Add the triples of the nodes in a value of a dropped subject or graph.

        Node map generation still flattens nested nodes and separately named
        graphs in the value, lists included; only triples belonging to the
        dropped subject or graph, and its lists, are omitted (JSON-LD 1.1 API,
        sections 7.2 and 8.1).
        """
        list_value = self._list_value(
            context, node, node_context=node_context, term=term
        )
        if list_value is not None:
            list_context, list_node_context, members = list_value
            member_list = members if isinstance(members, list) else [members]
            for item_context, item_node_context, member in self._expand_array_items(
                list_context, term, member_list, node_context=list_node_context
            ):
                self._add_nested_nodes(
                    dataset,
                    graph,
                    item_context,
                    term,
                    member,
                    node_context=item_node_context,
                )
        elif isinstance(node, dict):
            _, value_context = self._node_context(
                context, node, node_context=node_context, term=term
            )
            if not (
                value_context.get_language(node)
                or any(k in node for k in value_context.get_keys(VALUE))
            ):
                self._add_to_graph(
                    dataset, graph, context, node, node_context=node_context, term=term
                )

    def _parse_container(
        self, context: Context, term: Term, obj: dict[str, Any]
    ) -> list[Any]:
        if LANG in term.container:
            lang_nodes: list[tuple[str, str | None]] = []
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
                        raise JSONLDException("invalid language map value")
                    lang_nodes.append((v, language))
            return lang_nodes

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
                if not self._is_vocab_keyword(context, term, o)
            ]

        elif INDEX in term.container:
            obj_nodes = []
            for key, nodes in obj.items():
                if not isinstance(nodes, list):
                    nodes = [nodes]
                for node in nodes:
                    if v11 and term.index and key not in context.get_keys(NONE):
                        if self._is_vocab_keyword(context, term, node):
                            continue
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
        node_context: Context | None = None,
        term: Term | None = None,
    ) -> tuple[Context, Context]:
        if not topcontext:
            context = cls._map_context(context, node_context, term, node)
        local_ctx = context if topcontext else cls._local_context(context, node)
        type_ctx = local_ctx.get_context_for_type(node)
        return local_ctx, type_ctx

    @classmethod
    def _expands_to_null(
        cls,
        context: Context,
        obj: Any,
        node_context: Context | None = None,
        term: Term | None = None,
    ) -> bool:
        """Whether expansion turns ``obj`` into null (Expansion steps 15.3, 18)."""
        if not isinstance(obj, dict):
            return obj is None
        local_ctx, context = cls._node_context(
            context, obj, node_context=node_context, term=term
        )
        # Step 13.3 drops a key that is neither a keyword nor expands to an IRI;
        # steps 13.4.6.1 and 13.4.9.1 drop @included and @direction in JSON-LD 1.0;
        # step 13.10 drops properties whose value expands to null (unless @type: @json).
        keys: set[str] = set()
        for k, v in obj.items():
            if k == CONTEXT:
                continue
            expanded = (
                k if k in NODE_KEYS or k in (INDEX, DIRECTION) else context.expand(k)
            )
            if not expanded:
                continue
            if expanded in (INCLUDED, DIRECTION) and context.version < 1.1:
                continue
            prop_term = context.terms.get(k)
            if expanded not in (VALUE, LANG, INDEX, DIRECTION) and not (
                prop_term and prop_term.type == JSON
            ):
                if v is None:
                    continue
                is_map_container = bool(
                    prop_term
                    and isinstance(v, dict)
                    and (
                        LANG in prop_term.container
                        or INDEX in prop_term.container
                        or (
                            context.version >= 1.1
                            and (
                                ID in prop_term.container or TYPE in prop_term.container
                            )
                        )
                    )
                )
                if (
                    expanded not in NODE_KEYS
                    and not is_map_container
                    and isinstance(v, dict)
                    and cls._expands_to_null(
                        context.get_context_for_term(prop_term),
                        v,
                        node_context=context,
                        term=prop_term,
                    )
                ):
                    continue
            keys.add(k)
        if keys & set(context.get_keys(VALUE)):
            value = context.get_value(obj)
            return local_ctx.get_type(obj) not in local_ctx.get_keys(JSON) and (
                value is None or value == []
            )
        if keys & set(context.get_keys(SET)):
            return cls._expands_to_null(
                context, context.get_set(obj), node_context=context
            )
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
        nested_contexts: dict[tuple[Context, str], Context] | None = None,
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
                if nested_contexts is not None and (context, key) in nested_contexts:
                    nest_ctx = nested_contexts[context, key]
                else:
                    nest_ctx = context.get_context_for_term(context.terms.get(key))
                    if nested_contexts is not None:
                        nested_contexts[context, key] = nest_ctx
                values = value if isinstance(value, list) else [value]
                for v in values:
                    if not isinstance(v, dict):
                        return False, False, False, UNDEF
                    ok, nested_graph, nested_id, nested_set = cls._inspect_graph_node(
                        nest_ctx, v, allowed, nested_contexts=nested_contexts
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
            # Container maps (@language, @index, and in 1.1 @id/@type) hold map
            # entries rather than a node object, so keys such as "@context" are
            # map keys and expansion always yields an array (never null).
            is_map_container = bool(
                term
                and isinstance(value, dict)
                and (
                    LANG in term.container
                    or INDEX in term.container
                    or (
                        context.version >= 1.1
                        and (ID in term.container or TYPE in term.container)
                    )
                )
            )
            # Expansion drops a null value (step 13.10), read with the term's
            # property-scoped context (steps 3 and 8); the value of a @json
            # term is a JSON literal as it is (steps 13.6, 15.2).
            if (
                not is_map_container
                and not (term and term.type == JSON)
                and cls._expands_to_null(context.get_context_for_term(term), value)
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
        nested_contexts: dict[tuple[Context, str], Context] | None = None,
    ) -> tuple[Context, dict[str, Any], bool]:
        while True:
            if not topcontext and CONTEXT in node:
                context = cls._local_context(context, node)
                topcontext = True
            only_allowed, _, _, set_val = cls._inspect_graph_node(
                context, node, (SET, INDEX), nested_contexts=nested_contexts
            )
            if not only_allowed or not isinstance(set_val, dict):
                return context, node, topcontext
            node = set_val
            topcontext = False
            if nested_contexts is not None:
                nested_contexts.clear()

    @classmethod
    def _graph_object_info(cls, context: Context, obj: Any) -> tuple[bool, bool]:
        if not isinstance(obj, dict):
            return False, False
        if CONTEXT not in obj and context.propagate is False and context.parent:
            local_ctx = context.parent
        else:
            local_ctx = cls._local_context(context, obj)
        only_allowed, has_graph, has_id, _ = cls._inspect_graph_node(
            local_ctx, obj, (GRAPH, ID, INDEX)
        )
        if only_allowed and has_graph:
            return True, has_id
        return False, False

    @classmethod
    def _has_only_graph(
        cls,
        context: Context,
        node: dict[str, Any],
        nested_contexts: dict[tuple[Context, str], Context] | None = None,
    ) -> bool:
        """Whether expanding ``node`` leaves only its ``@graph`` entry
        (JsonLdProcessor expand() step 8.1)."""
        only_allowed, has_graph, _, _ = cls._inspect_graph_node(
            context, node, (GRAPH,), nested_contexts=nested_contexts
        )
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
        list_value = self._list_value(
            context, node, node_context=node_context, term=term
        )
        if list_value is not None:
            if inlist and not self.allow_lists_of_lists:
                # type error: Return value expected
                return  # type: ignore[return-value]
            list_context, list_node_context, node_list = list_value
            return self._add_list(
                dataset,
                graph,
                list_context,
                term,
                node_list,
                node_context=list_node_context,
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

        local_context, value_context = self._node_context(
            context, node, node_context=node_context, term=term
        )
        lang = value_context.get_language(node)
        datatype = local_context.get_type(node) if lang is None else None
        value = value_context.get_value(node)
        if isinstance(datatype, str) and datatype in local_context.get_keys(JSON):
            node = self._to_typed_json_value(value)
            datatype = node[TYPE]
            value = node[VALUE]

        if lang is not None or any(k in node for k in value_context.get_keys(VALUE)):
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
                    raise JSONLDException("invalid typed value")
                if local_context.version >= 1.1 and _KEYWORD_FORM.fullmatch(datatype):
                    datatype = None
                else:
                    iri = local_context.expand(datatype)
                    if not (iri or coerced or datatype in local_context.terms):
                        iri = local_context.resolve_iri(datatype)
                    datatype = iri
                if datatype is not None and not _SCHEME.match(datatype):
                    raise JSONLDException("invalid typed value")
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
        if context.version < 1.1:
            return value in _KEYWORDS_1_0
        return value in KEYWORDS or _KEYWORD_FORM.fullmatch(value) is not None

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

        for item_context, item_node_ctx, node in self._expand_array_items(
            context, term, node_list, node_context=item_node_context
        ):
            # A member that expansion drops (5.1.2, step 5.2.3) or a @vocab
            # keyword dropped by Node Map Generation gets no list cell; nor
            # does a list in a list when lists of lists are not allowed.
            if (
                self._expands_to_null(
                    item_context, node, node_context=item_node_ctx, term=term
                )
                or (term and self._is_vocab_keyword(item_context, term, node))
                or (
                    not self.allow_lists_of_lists
                    and self._list_value(
                        item_context, node, node_context=item_node_ctx, term=term
                    )
                    is not None
                )
            ):
                continue

            obj = self._to_object(
                dataset,
                graph,
                item_context,
                term,
                node,
                inlist=True,
                node_context=item_node_ctx,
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
        cls,
        context: Context,
        term: Term | None,
        items: Iterable[Any],
        node_context: Context | None = None,
    ) -> list[tuple[Context, Context | None, Any]]:
        # Expansion (5.1.2) turns a set object into its value, even null (step
        # 17.2). An array item is a list under an @list term (step 5.2.2);
        # otherwise its items join the array (step 5.2.3).
        expanded: list[tuple[Context, Context | None, Any]] = []
        for item in items:
            item_context, item_node_context, item = cls._set_value(
                context, item, node_context=node_context, term=term
            )
            if not isinstance(item, list) or (term and LIST in term.container):
                expanded.append((item_context, item_node_context, item))
            else:
                expanded += cls._expand_array_items(
                    item_context, term, item, node_context=item_node_context
                )
        return expanded

    @staticmethod
    def _to_typed_json_value(value: Any) -> dict[str, str]:
        return {
            TYPE: RDF.JSON,
            VALUE: _json_lexical(value),
        }

    def _to_list_nodes(
        self,
        context: Context,
        node_context: Context,
        term: Term,
        obj: Any,
    ) -> tuple[Context, Context | None, list[Any]]:
        # Expansion (5.1.2) expands the value first, ignores it if that gives
        # null (step 13.10), and makes a list of it unless it is one (13.11).
        item_node_context: Context | None = node_context
        if term.type == JSON:
            obj = self._to_typed_json_value(obj)
        else:
            context, item_node_context, obj = self._set_value(
                context, obj, node_context=item_node_context, term=term
            )
            if self._expands_to_null(
                context, obj, node_context=item_node_context, term=term
            ):
                return context, item_node_context, []
            if isinstance(obj, dict):
                list_value = self._list_value(
                    context, obj, node_context=item_node_context, term=term
                )
                if list_value is not None:
                    context, item_node_context, obj = list_value
        return context, item_node_context, [obj if isinstance(obj, list) else [obj]]

    @classmethod
    def _list_value(
        cls,
        context: Context,
        obj: Any,
        node_context: Context | None = None,
        term: Term | None = None,
    ) -> tuple[Context, Context | None, Any] | None:
        if isinstance(obj, list):
            return context, node_context, obj
        if isinstance(obj, dict):
            _, local_context = cls._node_context(
                context, obj, node_context=node_context, term=term
            )
            if any(k in obj for k in local_context.get_keys(LIST)):
                return cls._set_value(
                    local_context,
                    local_context.get_list(obj),
                    node_context=local_context,
                    term=term,
                )
        return None

    @classmethod
    def _set_value(
        cls,
        context: Context,
        obj: Any,
        node_context: Context | None = None,
        term: Term | None = None,
    ) -> tuple[Context, Context | None, Any]:
        while isinstance(obj, dict):
            _, local_context = cls._node_context(
                context, obj, node_context=node_context, term=term
            )
            if not any(k in obj for k in local_context.get_keys(SET)):
                break
            context = local_context
            node_context = local_context
            obj = local_context.get_set(obj)
        return context, node_context, obj
