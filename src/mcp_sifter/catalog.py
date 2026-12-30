"""Catalog loading, canonical serialization, token estimation, and hashing utilities."""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence


def compact_json(obj: Any) -> str:
    """Serialize an object to deterministic compact JSON (UTF-8, no extra spaces)."""
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False)


def canonical_json(obj: Any) -> str:
    """Serialize an object to canonical sorted-key compact JSON for hashing."""
    return json.dumps(obj, separators=(",", ":"), sort_keys=True, ensure_ascii=False)


def compact_json_bytes(obj: Any) -> int:
    """UTF-8 byte length of compact JSON serialization."""
    return len(compact_json(obj).encode("utf-8"))


def compact_json_chars(obj: Any) -> int:
    """Character length of compact JSON serialization."""
    return len(compact_json(obj))


def estimate_tokens(chars: int) -> int:
    """Standard lightweight token estimate (~4 UTF-8 characters per token)."""
    return int(round(chars / 4.0))


def sha256_file(path: str | Path) -> str:
    """Compute hex SHA-256 digest of a file on disk."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_canonical(obj: Any) -> str:
    """Compute hex SHA-256 digest of canonical JSON representation."""
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class LoadedCatalog:
    """Normalized container for an MCP tools catalog loaded from JSON."""

    tools: list[dict[str, Any]]
    source_path: str | None
    source_format: str
    raw_file_bytes: int | None
    source_sha256: str | None


def extract_tools_list(payload: Any) -> tuple[list[dict[str, Any]], str]:
    """Extract a list of MCP tool dicts from common MCP JSON layouts.

    Supported formats:
      1. JSON-RPC `tools/list` response: `{"jsonrpc": "2.0", "result": {"tools": [...]}}`
      2. Catalog wrapper object: `{"tools": [...]}`
      3. Bare JSON array of tool dicts: `[...]`
    """
    if isinstance(payload, list):
        tools = payload
        fmt = "bare_list"
    elif isinstance(payload, Mapping):
        if "result" in payload and isinstance(payload["result"], Mapping) and isinstance(
            payload["result"].get("tools"), list
        ):
            tools = payload["result"]["tools"]
            fmt = "jsonrpc_tools_list"
        elif isinstance(payload.get("tools"), list):
            tools = payload["tools"]
            fmt = "catalog_wrapper"
        else:
            raise ValueError(
                "Unsupported JSON object: expected {'tools': [...]} or {'result': {'tools': [...]}}."
            )
    else:
        raise ValueError(f"Unsupported catalog payload type: {type(payload).__name__}")

    normalized: list[dict[str, Any]] = []
    for idx, item in enumerate(tools):
        if not isinstance(item, Mapping) or "name" not in item:
            raise ValueError(f"Invalid tool entry at index {idx}: missing 'name' field.")
        normalized.append(copy.deepcopy(dict(item)))
    return normalized, fmt


def load_catalog(source: str | Path | Sequence[Mapping[str, Any]] | Mapping[str, Any]) -> LoadedCatalog:
    """Load an MCP tool catalog from a JSON file path or in-memory object."""
    if isinstance(source, (str, Path)):
        path = Path(source).expanduser()
        raw_bytes = path.read_bytes()
        payload = json.loads(raw_bytes.decode("utf-8"))
        tools, fmt = extract_tools_list(payload)
        return LoadedCatalog(
            tools=tools,
            source_path=str(path),
            source_format=fmt,
            raw_file_bytes=len(raw_bytes),
            source_sha256=hashlib.sha256(raw_bytes).hexdigest(),
        )

    tools, fmt = extract_tools_list(source)
    return LoadedCatalog(
        tools=tools,
        source_path=None,
        source_format=fmt,
        raw_file_bytes=compact_json_bytes(tools),
        source_sha256=sha256_canonical(tools),
    )
