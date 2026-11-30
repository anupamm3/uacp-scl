"""Property-based tests for UACP-SCL using Hypothesis."""

from __future__ import annotations

import asyncio
from typing import Any

from hypothesis import given, settings
from hypothesis import strategies as st

from uacp.adapters.schema_tools import normalize_schema_for
from uacp.memory.whiteboard.inmem_backend import InMemoryWhiteboardBackend
from uacp.memory.whiteboard.sqlite_backend import SqliteWhiteboardBackend
from uacp.scl.ast import Document, Example, Identity, Output, Variable
from uacp.scl.parser import format as scl_format
from uacp.scl.parser import parse as scl_parse

# ── 1. SCL Parser Round-Trip Properties ─────────────────────────────

safe_text_chars = st.characters(
    blacklist_categories=("Cs", "Cc"),
    blacklist_characters="<>&\"'\r\n",
)
st_safe_text = (
    st.text(alphabet=safe_text_chars, min_size=1, max_size=30).map(str.strip).filter(bool)
)

st_identifier = st.from_regex(r"^[a-z_][a-z0-9_]{0,8}$", fullmatch=True)
st_dotted_path = st.lists(st_identifier, min_size=1, max_size=3).map(lambda p: ".".join(p))

st_identity = st.builds(
    Identity,
    profile=st_identifier,
    tone=st.one_of(st.none(), st_safe_text),
    body=st_safe_text,
)

st_variable = st.builds(
    Variable,
    name=st_identifier,
    source=st_dotted_path,
    type=st.sampled_from(["text", "json"]),
    template=st.one_of(st.none(), st_safe_text),
)

st_example = st.builds(
    Example,
    pair=st.booleans(),
    input=st_safe_text,
    output=st_safe_text,
)

st_output = st.builds(
    Output,
    format=st.sampled_from(["json_schema", "markdown"]),
    strict=st.booleans(),
    body=st.just('{"type": "object"}'),
    schema=st.just({"type": "object"}),
)

st_document = st.builds(
    Document,
    version=st.sampled_from(["1"]),
    identity=st_identity,
    variables=st.lists(st_variable, max_size=2, unique_by=lambda v: v.name),
    examples=st.lists(st_example, max_size=2),
    output=st.one_of(st.none(), st_output),
)


@settings(max_examples=50, deadline=None)
@given(doc=st_document)
def test_property_scl_parser_roundtrip(doc: Document) -> None:
    """parse(format(doc)) must reproduce an identical AST."""
    formatted = scl_format(doc)
    reparsed = scl_parse(formatted, store_spans=False)
    # Check identity
    if doc.identity is not None:
        assert reparsed.identity is not None
        assert reparsed.identity.profile == doc.identity.profile
        assert reparsed.identity.body.strip() == doc.identity.body.strip()
    else:
        assert reparsed.identity is None

    # Check variables
    assert len(reparsed.variables) == len(doc.variables)
    for v_orig, v_reparsed in zip(doc.variables, reparsed.variables, strict=False):
        assert v_orig.name == v_reparsed.name
        assert v_orig.source == v_reparsed.source
        assert v_orig.type == v_reparsed.type

    # Check examples
    assert len(reparsed.examples) == len(doc.examples)
    for ex_orig, ex_reparsed in zip(doc.examples, reparsed.examples, strict=False):
        assert ex_orig.input.strip() == ex_reparsed.input.strip()
        assert ex_orig.output.strip() == ex_reparsed.output.strip()

    # Re-formatting parsed output produces exact string idempotence
    assert scl_format(reparsed) == formatted


# ── 2. Schema Normalizer Idempotence Properties ──────────────────────

st_primitive_type = st.sampled_from(["string", "integer", "number", "boolean"])


def st_json_schema() -> st.SearchStrategy[dict[str, Any]]:
    """Generate arbitrary JSON schemas including keywords that get stripped/normalized."""
    return st.fixed_dictionaries(
        {
            "type": st.just("object"),
            "properties": st.dictionaries(
                keys=st_identifier,
                values=st.fixed_dictionaries(
                    {
                        "type": st_primitive_type,
                        "description": st.one_of(st.none(), st_safe_text),
                        "default": st.one_of(st.none(), st.just("default_val")),
                        "pattern": st.one_of(st.none(), st.just("^[a-z]+$")),
                    }
                ),
                max_size=3,
            ),
            "required": st.lists(st_identifier, max_size=2),
            "additionalProperties": st.booleans(),
        }
    )


@settings(max_examples=40, deadline=None)
@given(
    style=st.sampled_from(["openai_strict", "gemini", "plain"]),
    schema=st_json_schema(),
)
def test_property_schema_normalizer_idempotence(style: str, schema: dict[str, Any]) -> None:
    """normalize_schema_for must be idempotent for all styles."""
    norm1 = normalize_schema_for(style, schema)
    norm2 = normalize_schema_for(style, norm1)
    assert norm1 == norm2


# ── 3. Hop Counter Monotonicity Properties ───────────────────────────


@settings(max_examples=20, deadline=None)
@given(steps=st.integers(min_value=1, max_value=15))
def test_property_hop_counter_monotonicity_inmem(steps: int) -> None:
    """Sequential incr_hop calls strictly increase by 1 and never decrease in memory."""

    async def _run() -> None:
        backend = InMemoryWhiteboardBackend()
        session_id = await backend.create_session(ttl_s=60.0, max_hops=100)
        last_hop = 0
        for _ in range(steps):
            hop = await backend.incr_hop(session_id)
            assert hop == last_hop + 1
            last_hop = hop

    asyncio.run(_run())


@settings(max_examples=20, deadline=None)
@given(steps=st.integers(min_value=1, max_value=15))
def test_property_hop_counter_monotonicity_sqlite(steps: int) -> None:
    """Sequential incr_hop calls strictly increase by 1 and never decrease in SQLite."""

    async def _run() -> None:
        backend = SqliteWhiteboardBackend(db_path=":memory:")
        session_id = await backend.create_session(ttl_s=60.0, max_hops=100)
        last_hop = 0
        for _ in range(steps):
            hop = await backend.incr_hop(session_id)
            assert hop == last_hop + 1
            last_hop = hop
        backend.close_db()

    asyncio.run(_run())


# ── 4. Whiteboard Hash Chain Integrity Properties ───────────────────


@settings(max_examples=25, deadline=None)
@given(
    writes=st.lists(
        st.tuples(
            st_identifier,
            st.dictionaries(
                keys=st_identifier,
                values=st.integers(min_value=0, max_value=100),
                max_size=2,
            ),
        ),
        min_size=1,
        max_size=5,
    )
)
def test_property_whiteboard_hash_chain_integrity(
    writes: list[tuple[str, dict[str, Any]]],
) -> None:
    """Valid writes produce verify_chain() == True; direct tampering fails."""

    async def _run() -> None:
        backend = InMemoryWhiteboardBackend()
        session_id = await backend.create_session(ttl_s=60.0)

        # Execute valid writes
        for key, val in writes:
            await backend.put(session_id=session_id, key=key, value=val, author="agent")

        # Verify integrity on untampered chain
        report = await backend.verify_chain(session_id)
        assert report.is_valid is True

        # Introduce direct tampering in memory
        target_key = writes[0][0]
        sess = backend._sessions[session_id]
        sess.state[target_key] = sess.state[target_key].model_copy(
            update={"value": {"corrupted": True}}
        )

        # Tampered state fails verification
        tampered_report = await backend.verify_chain(session_id)
        assert tampered_report.is_valid is False

    asyncio.run(_run())
