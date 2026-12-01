"""
Semantic search for services (archive-backend): proxies to the GPU host, so clients need one address and one key.

    POST /v1/embeddings                                   -> EMBEDDINGS_URL/v1/embeddings (ai_trns.embeddings.service)
    GET  /v1/models                                       -> EMBEDDINGS_URL/v1/models
    POST /qdrant/collections/{name}/points/query/groups   -> QDRANT_URL/collections/{name}/points/query/groups
    POST /qdrant/collections/{name}/points/query          -> QDRANT_URL/collections/{name}/points/query
    GET  /qdrant/collections/{name}                       -> QDRANT_URL/collections/{name}

Only service keys (AI_TRNS_API_KEYS), not user tokens. Qdrant is read-only: these routes only, collections from
QDRANT_COLLECTIONS (also any lookup_from / with_lookup collection in the body). Bodies go both ways as they are, the
upstream's status included; the upstream keys are added here. Proxy errors (no upstream, timeout): 502 / 503 / 504,
OpenAI-shaped on /v1/*. Every response has Server-Timing: upstream;dur=<ms>, total;dur=<ms>.
"""
import json
import socket
import time
import urllib.error
import urllib.request
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from starlette.concurrency import run_in_threadpool

from . import config
from .auth import Principal, principal

router = APIRouter()


def service(who: Principal = Depends(principal)) -> Principal:
    if not (who.owner.startswith("key:") or who.owner == "open"):
        raise HTTPException(403, "service API key required")
    return who


class ProxyError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status, self.message = status, message


def _forward(method: str, url: str, body: Optional[bytes], headers: dict, timeout: float):
    """(status, content type, body) of the upstream; its 4xx/5xx too"""
    req = urllib.request.Request(url, data=body, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.headers.get("Content-Type", "application/json"), r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers.get("Content-Type", "application/json"), e.read()
    except (socket.timeout, TimeoutError):
        raise ProxyError(504, f"upstream did not answer in {timeout:g} s")
    except urllib.error.URLError as e:
        if isinstance(e.reason, (socket.timeout, TimeoutError)):
            raise ProxyError(504, f"upstream did not answer in {timeout:g} s")
        raise ProxyError(502, f"upstream unreachable: {e.reason}")
    except OSError as e:
        raise ProxyError(502, f"upstream unreachable: {e}")


async def _proxy(request: Request, base: str, path: str, headers: dict, timeout: float, openai: bool,
                 body: Optional[bytes] = None) -> Response:
    t0 = time.perf_counter()
    upstream = 0.0
    try:
        if not base:
            raise ProxyError(503, "not configured on this server")
        if body is None and request.method == "POST":
            body = await request.body()
        if body is not None:
            headers = {**headers, "Content-Type": "application/json"}
        t1 = time.perf_counter()
        status, ctype, data = await run_in_threadpool(_forward, request.method, base + path, body, headers, timeout)
        upstream = time.perf_counter() - t1
        resp = Response(data, status_code=status, media_type=ctype)
    except ProxyError as e:
        content = ({"error": {"message": e.message, "type": "server_error", "param": None, "code": "upstream"}}
                   if openai else {"detail": e.message})
        resp = JSONResponse(content, status_code=e.status)
    resp.headers["Server-Timing"] = (f"upstream;dur={upstream * 1000:.1f}, "
                                     f"total;dur={(time.perf_counter() - t0) * 1000:.1f}")
    return resp


def _embeddings_headers() -> dict:
    return {"Authorization": f"Bearer {config.EMBEDDINGS_KEY}"} if config.EMBEDDINGS_KEY else {}


@router.post("/v1/embeddings", dependencies=[Depends(service)])
async def embeddings(request: Request):
    return await _proxy(request, config.EMBEDDINGS_URL, "/v1/embeddings", _embeddings_headers(),
                        config.EMBEDDINGS_TIMEOUT, openai=True)


@router.get("/v1/models", dependencies=[Depends(service)])
async def models(request: Request):
    return await _proxy(request, config.EMBEDDINGS_URL, "/v1/models", _embeddings_headers(),
                        config.EMBEDDINGS_TIMEOUT, openai=True)


def _allowed(name: str):
    if name not in config.QDRANT_COLLECTIONS:
        raise HTTPException(403, f"collection {name!r} is not open to clients")


def lookup_collections(node) -> set:
    """Collections a Qdrant query body reads besides its own: lookup_from / with_lookup, nested prefetches included"""
    found = set()
    if isinstance(node, dict):
        for key, value in node.items():
            if key in ("lookup_from", "with_lookup"):
                if isinstance(value, str):
                    found.add(value)
                elif isinstance(value, dict):
                    found.add(value.get("collection"))
            found |= lookup_collections(value)
    elif isinstance(node, list):
        for item in node:
            found |= lookup_collections(item)
    return found


def _qdrant_headers() -> dict:
    return {"api-key": config.QDRANT_KEY} if config.QDRANT_KEY else {}


async def _qdrant_query(request: Request, name: str, path: str) -> Response:
    _allowed(name)
    body = await request.body()
    try:
        parsed = json.loads(body) if body else None
    except ValueError:
        parsed = None  # Qdrant itself answers 400
    for other in lookup_collections(parsed):
        if not isinstance(other, str):
            raise HTTPException(400, "lookup collection must be a string")
        _allowed(other)
    return await _proxy(request, config.QDRANT_URL, path, _qdrant_headers(), config.QDRANT_TIMEOUT, openai=False,
                        body=body)


@router.post("/qdrant/collections/{name}/points/query/groups", dependencies=[Depends(service)])
async def qdrant_query_groups(name: str, request: Request):
    return await _qdrant_query(request, name, f"/collections/{name}/points/query/groups")


@router.post("/qdrant/collections/{name}/points/query", dependencies=[Depends(service)])
async def qdrant_query(name: str, request: Request):
    return await _qdrant_query(request, name, f"/collections/{name}/points/query")


@router.get("/qdrant/collections/{name}", dependencies=[Depends(service)])
async def qdrant_collection(name: str, request: Request):
    _allowed(name)
    return await _proxy(request, config.QDRANT_URL, f"/collections/{name}", _qdrant_headers(),
                        config.QDRANT_TIMEOUT, openai=False)
