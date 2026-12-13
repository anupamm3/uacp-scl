"""Schema conversion and extraction utilities for adapter payloads."""

from __future__ import annotations

import copy
import json
import re
from typing import Any, Literal

from jsonschema import Draft7Validator  # type: ignore[import-untyped]

# Table-driven keyword exclusion lists.
# Verified against OpenAI Structured Outputs official documentation (strict: true):
# Rejects pattern, minLength, maxLength, minimum, maximum, multipleOf, format,
# patternProperties, unevaluatedProperties, propertyNames, minProperties, maxProperties,
# unevaluatedItems, contains, minContains, maxContains, minItems, maxItems, uniqueItems,
# default, $schema, and $id.
OPENAI_STRICT_UNSUPPORTED_KEYWORDS: frozenset[str] = frozenset(
    {
        "$schema",
        "$id",
        "minLength",
        "maxLength",
        "pattern",
        "format",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
        "patternProperties",
        "unevaluatedProperties",
        "propertyNames",
        "minProperties",
        "maxProperties",
        "unevaluatedItems",
        "contains",
        "minContains",
        "maxContains",
        "minItems",
        "maxItems",
        "uniqueItems",
        "default",
    }
)

# Verified against Google Gemini API / OpenAPI 3.0 Schema official documentation:
# Rejects $schema, $id, patternProperties, dependentRequired, dependentSchemas,
# if, then, else, readOnly, writeOnly, unevaluatedProperties, unevaluatedItems,
# contains, minContains, maxContains, propertyNames, minProperties, maxProperties.
GEMINI_UNSUPPORTED_KEYWORDS: frozenset[str] = frozenset(
    {
        "$schema",
        "$id",
        "patternProperties",
        "dependentRequired",
        "dependentSchemas",
        "if",
        "then",
        "else",
        "readOnly",
        "writeOnly",
        "unevaluatedProperties",
        "unevaluatedItems",
        "contains",
        "minContains",
        "maxContains",
        "propertyNames",
        "minProperties",
        "maxProperties",
    }
)

_CODE_FENCE_REGEX = re.compile(
    r"```(?:([a-zA-Z][a-zA-Z0-9_-]*)[ \t]*(?:\r?\n|$))?\s*([\s\S]*?)```"
)
_PARSE_FAILED = object()


def _clean_lenient_json(raw: str) -> str:
    """Clean common LLM JSON syntax issues such as comments and trailing commas."""
    # Remove single-line comments
    cleaned = re.sub(r"//.*$", "", raw, flags=re.MULTILINE)
    # Remove multi-line comments
    cleaned = re.sub(r"/\*[\s\S]*?\*/", "", cleaned)
    # Remove trailing commas before closing braces/brackets
    cleaned = re.sub(r",\s*([}\]])", r"\1", cleaned)
    return cleaned


def _resolve_expected_type(
    schema: dict[str, Any] | None,
    expected_type: Literal["object", "array", "any"] | None,
) -> Literal["object", "array", "any"]:
    """Determine expected JSON root container type from explicit hint or Draft-07 schema."""
    if expected_type is not None:
        return expected_type
    if schema is not None:
        root_type = schema.get("type")
        if root_type == "object" or (
            root_type is None and isinstance(schema.get("properties"), dict)
        ):
            return "object"
        if root_type == "array":
            return "array"
    return "any"


def _matches_expected_type(value: Any, target_type: Literal["object", "array", "any"]) -> bool:
    """Return True if parsed value matches expected root JSON container type."""
    if target_type == "object":
        return isinstance(value, dict)
    if target_type == "array":
        return isinstance(value, list)
    return isinstance(value, (dict, list))


def _try_parse_json(raw: str, lenient: bool = False) -> Any:
    """Parse JSON text safely, returning _PARSE_FAILED on decode failure."""
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        if lenient:
            try:
                return json.loads(_clean_lenient_json(raw))
            except json.JSONDecodeError:
                pass
    return _PARSE_FAILED


def _collect_balanced_json_candidates(
    text: str,
    *,
    allowed_openers: tuple[str, ...] = ("{", "["),
    target_type: Literal["object", "array", "any"] = "any",
    lenient: bool = False,
) -> list[tuple[int, Any]]:
    """Collect balanced top-level JSON candidates matching allowed container openers.

    Tracks string literals and escape sequences so brackets/braces inside strings
    do not corrupt depth counting. Advances past successfully parsed top-level blocks
    and skips unmatched openers or non-JSON Python slices such as ``items[-1]``.
    """
    length = len(text)
    idx = 0
    candidates: list[tuple[int, Any]] = []

    while idx < length:
        char = text[idx]
        if char not in allowed_openers:
            idx += 1
            continue

        start_idx = idx
        stack: list[str] = []
        in_string = False
        escape = False
        matched = False

        scan_idx = start_idx
        while scan_idx < length:
            c = text[scan_idx]
            if in_string:
                if escape:
                    escape = False
                elif c == "\\":
                    escape = True
                elif c == '"':
                    in_string = False
            else:
                if c == '"':
                    in_string = True
                elif c in ("{", "["):
                    stack.append(c)
                elif c == "}":
                    if not stack or stack[-1] != "{":
                        break
                    stack.pop()
                    if not stack:
                        matched = True
                        break
                elif c == "]":
                    if not stack or stack[-1] != "[":
                        break
                    stack.pop()
                    if not stack:
                        matched = True
                        break
            scan_idx += 1

        if matched:
            candidate = text[start_idx : scan_idx + 1]
            parsed = _try_parse_json(candidate, lenient=lenient)
            if parsed is not _PARSE_FAILED and _matches_expected_type(parsed, target_type):
                candidates.append((len(candidate), parsed))
                idx = scan_idx + 1
                continue
        idx += 1

    return candidates


def _pick_best_candidate(
    candidates: list[tuple[int, Any]],
    schema: dict[str, Any] | None = None,
) -> Any:
    """Select the best candidate: largest schema-valid value, else largest parseable value."""
    if not candidates:
        return _PARSE_FAILED

    if schema is not None:
        try:
            validator = Draft7Validator(schema)
            valid = [(span_len, val) for span_len, val in candidates if validator.is_valid(val)]
            if valid:
                return max(valid, key=lambda item: item[0])[1]
        except Exception:
            pass

    return max(candidates, key=lambda item: item[0])[1]


def _find_balanced_json(
    text: str,
    lenient: bool = False,
    *,
    expected_type: Literal["object", "array", "any"] = "any",
    schema: dict[str, Any] | None = None,
) -> Any:
    """Find and parse the best balanced JSON object or array in text."""
    allowed_openers: tuple[str, ...] = (
        ("{",) if expected_type == "object" else ("[",) if expected_type == "array" else ("{", "[")
    )
    candidates = _collect_balanced_json_candidates(
        text,
        allowed_openers=allowed_openers,
        target_type=expected_type,
        lenient=lenient,
    )
    picked = _pick_best_candidate(candidates, schema=schema)
    return None if picked is _PARSE_FAILED else picked


def extract_json(
    text: str,
    lenient: bool = False,
    *,
    schema: dict[str, Any] | None = None,
    expected_type: Literal["object", "array", "any"] | None = None,
) -> Any:
    """Extract and parse JSON from text respecting optional expected root type or schema.

    When the schema or ``expected_type`` requires ``object``, array literals such as
    Python slices (``items[-1]``) are ignored and only balanced ``{ ... }`` objects are
    considered, preferring candidates that satisfy ``schema`` (or the largest top-level
    dictionary). Top-level ``[ ... ]`` extraction is enabled only when expecting
    ``array`` or when no root type constraint applies.

    Args:
        text: String containing JSON, potentially surrounded by markdown fences or prose.
        lenient: If True, attempts cleanup of trailing commas and comments.
        schema: Optional Draft-07 schema used to infer root type and rank candidates.
        expected_type: Explicit root container constraint (``object``, ``array``, ``any``).

    Returns:
        Parsed JSON container (dict or list).

    Raises:
        ValueError: If no matching valid JSON object or array can be parsed.
    """
    target_type = _resolve_expected_type(schema, expected_type)
    allowed_openers: tuple[str, ...] = (
        ("{",) if target_type == "object" else ("[",) if target_type == "array" else ("{", "[")
    )

    stripped = text.strip()
    if stripped:
        direct = _try_parse_json(stripped, lenient=False)
        if direct is not _PARSE_FAILED and _matches_expected_type(direct, target_type):
            return direct

    # 1. Check markdown code fences: prefer ```json fences first, then untagged ``` fences.
    # Explicitly tagged non-JSON code fences (e.g. ```python) are skipped here so code
    # literals inside examples do not shadow valid JSON.
    fence_matches = [
        ((match.group(1) or "").strip().lower(), match.group(2).strip())
        for match in _CODE_FENCE_REGEX.finditer(text)
    ]
    for allowed_langs in ({"json"}, {""}):
        fence_candidates: list[tuple[int, Any]] = []
        for lang, fence_content in fence_matches:
            if lang not in allowed_langs or not fence_content:
                continue
            fence_direct = _try_parse_json(fence_content, lenient=lenient)
            if fence_direct is not _PARSE_FAILED and _matches_expected_type(
                fence_direct, target_type
            ):
                fence_candidates.append((len(fence_content), fence_direct))
            else:
                fence_candidates.extend(
                    _collect_balanced_json_candidates(
                        fence_content,
                        allowed_openers=allowed_openers,
                        target_type=target_type,
                        lenient=lenient,
                    )
                )
        picked_fence = _pick_best_candidate(fence_candidates, schema=schema)
        if picked_fence is not _PARSE_FAILED:
            return picked_fence

    # 2. Scan raw text for balanced JSON candidates of the target container type
    candidates = _collect_balanced_json_candidates(
        text,
        allowed_openers=allowed_openers,
        target_type=target_type,
        lenient=lenient,
    )
    picked = _pick_best_candidate(candidates, schema=schema)
    if picked is not _PARSE_FAILED:
        return picked

    # 3. If lenient, attempt whole-text cleanup as a final fallback
    if lenient and stripped:
        direct_lenient = _try_parse_json(stripped, lenient=True)
        if direct_lenient is not _PARSE_FAILED and _matches_expected_type(
            direct_lenient, target_type
        ):
            return direct_lenient

    if target_type == "object":
        raise ValueError("No valid JSON object found in text")
    if target_type == "array":
        raise ValueError("No valid JSON array found in text")
    raise ValueError("No valid JSON object or array found in text")


def extract_xml_block(text: str, tag: str) -> str | None:
    """Return the inner text of an XML block <tag>...</tag>.

    Args:
        text: Input string containing XML tags.
        tag: Tag name to locate (e.g. 'identity', 'output').

    Returns:
        Inner content of the tag, or None if the tag is not present.
    """
    pattern = re.compile(rf"<{re.escape(tag)}(?:\s+[^>]*)?>(.*?)</{re.escape(tag)}>", re.DOTALL)
    match = pattern.search(text)
    if match:
        return match.group(1)
    return None


def _normalize_openai_strict_node(node: dict[str, Any]) -> None:
    """Recursively adapt a schema node for OpenAI strict structured outputs."""
    # Strip unsupported keywords
    for kw in OPENAI_STRICT_UNSUPPORTED_KEYWORDS:
        node.pop(kw, None)

    # Objects in strict mode require additionalProperties: false and all properties required
    is_object = node.get("type") == "object" or "properties" in node
    if is_object:
        node["additionalProperties"] = False
        if "properties" in node and isinstance(node["properties"], dict):
            existing_required = set(node.get("required", []))
            all_props = list(node["properties"].keys())

            # Convert optional properties to nullable unions
            for prop_name, prop_schema in node["properties"].items():
                if isinstance(prop_schema, dict) and prop_name not in existing_required:
                    # Check if already a nullable union
                    if "anyOf" in prop_schema and isinstance(prop_schema["anyOf"], list):
                        has_null = any(
                            isinstance(item, dict) and item.get("type") == "null"
                            for item in prop_schema["anyOf"]
                        )
                        if not has_null:
                            prop_schema["anyOf"].append({"type": "null"})
                    else:
                        node["properties"][prop_name] = {
                            "anyOf": [copy.deepcopy(prop_schema), {"type": "null"}]
                        }

            # All properties must now be listed in required
            node["required"] = all_props


def _normalize_gemini_node(node: dict[str, Any]) -> None:
    """Recursively strip keywords unsupported by Google Gemini."""
    for kw in GEMINI_UNSUPPORTED_KEYWORDS:
        node.pop(kw, None)


def _walk_and_normalize(schema: Any, provider_style: str) -> None:
    """Traverse and normalize all schema nodes recursively."""
    if not isinstance(schema, dict):
        return

    if provider_style == "openai_strict":
        _normalize_openai_strict_node(schema)
    elif provider_style == "gemini":
        _normalize_gemini_node(schema)

    # Recurse into known nested schema containers
    if "properties" in schema and isinstance(schema["properties"], dict):
        for child in schema["properties"].values():
            _walk_and_normalize(child, provider_style)

    if "items" in schema:
        if isinstance(schema["items"], dict):
            _walk_and_normalize(schema["items"], provider_style)
        elif isinstance(schema["items"], list):
            for child in schema["items"]:
                _walk_and_normalize(child, provider_style)

    for union_key in ("anyOf", "allOf", "oneOf"):
        if union_key in schema and isinstance(schema[union_key], list):
            for child in schema[union_key]:
                _walk_and_normalize(child, provider_style)

    for defs_key in ("$defs", "definitions"):
        if defs_key in schema and isinstance(schema[defs_key], dict):
            for child in schema[defs_key].values():
                _walk_and_normalize(child, provider_style)

    if "additionalProperties" in schema and isinstance(schema["additionalProperties"], dict):
        _walk_and_normalize(schema["additionalProperties"], provider_style)

    if "prefixItems" in schema and isinstance(schema["prefixItems"], list):
        for child in schema["prefixItems"]:
            _walk_and_normalize(child, provider_style)


def normalize_schema_for(provider_style: str, schema: dict[str, Any]) -> dict[str, Any]:
    """Normalize a JSON schema according to provider-specific constraints.

    Verification details:
    - "openai_strict": Verified against official OpenAI Structured Outputs docs.
      Requires additionalProperties: false on all objects, all properties must be in
      required with optional fields represented as anyOf nullable unions, and rejects
      constraints like minLength, maxLength, pattern, minimum, maximum, format, etc.
    - "gemini": Verified against Google GenAI / OpenAPI 3.0 subset docs. Rejects $schema,
      $id, patternProperties, dependentRequired, dependentSchemas, if/then/else, etc.
    - "plain": Passes through schema unchanged.

    Args:
        provider_style: Target style ("openai_strict", "gemini", or "plain").
        schema: Input JSON schema dictionary.

    Returns:
        Deep copy of the adapted JSON schema.
    """
    adapted = copy.deepcopy(schema)
    if provider_style == "plain":
        return adapted

    _walk_and_normalize(adapted, provider_style)
    return adapted
