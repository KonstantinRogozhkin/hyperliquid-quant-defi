"""JSON responses of routes whose ``response_model`` is documentation-only.

The big cached routes (``/analytics``, ``/payback``, ``/trades``, ``/v2/architecture``,
``/portfolios``, ``/portfolios/{id}``) declare a Pydantic ``response_model`` for OpenAPI but return
their payload through :func:`prevalidated_json`. A ``Response`` returned from a handler skips
FastAPI's response validation, so the model is never run on a request:

* no per-request validation of payloads that are already built, sanitized and cached;
* the bytes stay exactly those FastAPI produced before the models existed: they come from the same
  Pydantic ``dump_json`` serializer that FastAPI applied for the former ``-> dict[str, Any]`` return
  annotation, so a declared model can never reorder keys, fill defaults or coerce ``1`` to ``1.0``.
"""

from __future__ import annotations

from typing import Any

from fastapi import Response
from pydantic import TypeAdapter

_ANY_JSON = TypeAdapter(Any)
_ENTITY_HEADERS = frozenset({b"content-length", b"content-type"})


def prevalidated_json(payload: Any, response: Response) -> Response:
    """``payload`` as JSON with the headers the handler set on its injected ``response``.

    Matches FastAPI's own path for a non-``Response`` return value: Pydantic ``dump_json`` (``by_alias``)
    to bytes, ``application/json``, then the sub-response headers (``Cache-Control``, ``ETag``) appended.
    """
    out = Response(content=_ANY_JSON.dump_json(payload, by_alias=True), media_type="application/json")
    out.headers.raw.extend((k, v) for k, v in response.headers.raw if k.lower() not in _ENTITY_HEADERS)
    if response.status_code is not None:
        out.status_code = response.status_code
    return out


__all__ = ["prevalidated_json"]
