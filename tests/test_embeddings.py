"""Embeddings service (ai_trns.embeddings.service) with a fake model, and the API's proxies to it and to Qdrant
(ai_trns.api.semantic) against fake upstreams"""
import base64
import hashlib
import http.client
import json
import math
import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from ai_trns.embeddings import service as emb
from tests.conftest import H
from tests.test_auth import oidc, token  # noqa: F401  (fixture)

KEYS = {"indexer": "idx-key", "backend": "be-key"}
B = {"Authorization": "Bearer be-key"}


class FakeBackend:
    revision = "5617a9f61b028005a4858fdac845db406aefb181"

    def __init__(self, dim=4):
        self.dim = dim
        self.loaded = False
        self.loads = 0
        self.batches = []
        self.fail = None

    def count_tokens(self, texts, short=False):
        return [len(t.split()) + 2 for t in texts]

    def load(self):
        self.loaded = True
        self.loads += 1

    def unload(self):
        self.loaded = False

    def encode(self, texts):
        if self.fail:
            raise self.fail
        self.batches.append(list(texts))
        out = []
        for t in texts:
            raw = [b - 128 for b in hashlib.sha256(t.encode()).digest()[:self.dim]]
            norm = math.sqrt(sum(x * x for x in raw)) or 1
            out.append([x / norm for x in raw])
        return out


def vector_of(text, dim=4):
    return FakeBackend(dim).encode([text])[0]


@pytest.fixture
def svc():
    backend = FakeBackend()
    s = emb.Settings(keys=dict(KEYS), device="cpu", batch_size=2, max_items=5, max_tokens=6, max_body_mb=0.01)
    engine = emb.Engine(s, backend)
    backend.load()
    server = emb.make_server(engine, "127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield engine, f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def call(base, method, path, body=None, headers=None, conn=None):
    host = base.split("//")[1]
    c = conn or http.client.HTTPConnection(host, timeout=5)
    data = json.dumps(body).encode() if body is not None and not isinstance(body, bytes) else body
    c.request(method, path, body=data, headers={"Content-Type": "application/json", **(headers or {})})
    r = c.getresponse()
    payload = r.read()
    return r.status, (json.loads(payload) if payload else None)


def embed(base, body, headers=B):
    return call(base, "POST", "/v1/embeddings", {"model": "bge-m3", **body}, headers)


# ---------- the service

def test_health_needs_no_key_and_says_what_model_it_is(svc):
    _, base = svc
    status, body = call(base, "GET", "/health")
    assert status == 200
    assert body["loaded"] and body["model"] == "BAAI/bge-m3" and body["revision"] == FakeBackend.revision
    assert body["model_id"] == "BAAI/bge-m3@5617a9f6"
    assert (body["dim"], body["max_tokens"], body["max_items"], body["dtype"]) == (4, 6, 5, "float32")


def test_key_in_bearer_or_x_api_key_and_any_named_key(svc):
    _, base = svc
    assert embed(base, {"input": "a"}, {})[0] == 401
    status, body = embed(base, {"input": "a"}, {"Authorization": "Bearer wrong"})
    assert status == 401 and body["error"]["type"] == "authentication_error"
    assert embed(base, {"input": "a"}, {"Authorization": "Bearer be-key"})[0] == 200
    assert embed(base, {"input": "a"}, {"X-API-Key": "idx-key"})[0] == 200
    assert call(base, "GET", "/v1/models")[0] == 401
    status, body = call(base, "GET", "/v1/models", headers=B)
    assert status == 200 and body["data"][0]["id"] == "BAAI/bge-m3@5617a9f6"


def test_openai_response_in_input_order_with_usage(svc):
    _, base = svc
    status, body = embed(base, {"input": "שלום עולם"})
    assert status == 200
    assert body["object"] == "list" and body["model"] == "BAAI/bge-m3@5617a9f6"
    assert body["data"] == [{"object": "embedding", "index": 0, "embedding": vector_of("שלום עולם")}]
    assert body["usage"] == {"prompt_tokens": 4, "total_tokens": 4}


def test_batch_is_encoded_longest_first_in_sub_batches_and_answered_in_input_order(svc):
    engine, base = svc
    texts = ["a", "a b c d", "a b", "a b c", "x"]
    status, body = embed(base, {"input": texts})
    assert status == 200
    assert [d["index"] for d in body["data"]] == [0, 1, 2, 3, 4]
    assert [d["embedding"] for d in body["data"]] == [vector_of(t) for t in texts]
    assert engine.backend.batches == [["a b c d", "a b c"], ["a b", "a"], ["x"]]
    assert body["usage"]["prompt_tokens"] == sum(len(t.split()) + 2 for t in texts)


def test_base64_is_little_endian_float32(svc):
    _, base = svc
    status, body = embed(base, {"input": ["a b"], "encoding_format": "base64"})
    assert status == 200
    raw = base64.b64decode(body["data"][0]["embedding"])
    got = struct.unpack("<4f", raw)
    assert got == pytest.approx(vector_of("a b"), abs=1e-6)


@pytest.mark.parametrize("model", ["bge-m3", "BAAI/bge-m3", "baai/bge-m3", "BAAI/bge-m3@5617a9f6",
                                   "BAAI/bge-m3@" + FakeBackend.revision])
def test_model_names_that_are_this_model(svc, model):
    _, base = svc
    assert embed(base, {"input": "a", "model": model})[0] == 200


@pytest.mark.parametrize("model", ["text-embedding-3-small", "BAAI/bge-m3@deadbeef", None])
def test_other_models_are_refused(svc, model):
    _, base = svc
    status, body = embed(base, {"input": "a", "model": model})
    assert status == 400 and body["error"]["code"] == "model_not_found"


@pytest.mark.parametrize("body, code", [
    ({"input": ["a"] * 6}, "too_many_inputs"),
    ({"input": "a b c d e"}, "input_too_long"),
    ({"input": ""}, "invalid_input"),
    ({"input": []}, "invalid_input"),
    ({"input": [1, 2, 3]}, "invalid_input"),
    ({"input": [[1, 2]]}, "invalid_input"),
    ({"input": "a", "encoding_format": "int8"}, "invalid_encoding_format"),
    ({"input": "a", "dimensions": 256}, "invalid_dimensions"),
])
def test_bad_requests_are_400_not_silently_fixed(svc, body, code):
    _, base = svc
    status, answer = embed(base, body)
    assert status == 400, answer
    assert answer["error"]["code"] == code and answer["error"]["type"] == "invalid_request_error"


def test_too_long_input_names_the_item_and_truncate_is_explicit(svc):
    _, base = svc
    status, body = embed(base, {"input": ["a", "a b c d e f g"]})
    assert status == 400 and "input[1] has 9 tokens, at most 6" in body["error"]["message"]
    status, body = embed(base, {"input": ["a", "a b c d e f g"], "truncate": True})
    assert status == 200 and body["usage"]["prompt_tokens"] == 3 + 6


def test_body_limit_not_json_and_unknown_path(svc):
    _, base = svc
    status, body = embed(base, {"input": "a " * 10000})
    assert status == 413
    assert call(base, "POST", "/v1/embeddings", b"{nope", B)[0] == 400
    assert call(base, "POST", "/v1/other", {}, B)[0] == 404
    assert call(base, "GET", "/nope")[0] == 404


def test_gpu_out_of_memory_is_503_and_other_failures_500(svc):
    engine, base = svc

    class OutOfMemoryError(RuntimeError):
        pass

    engine.backend.fail = OutOfMemoryError("CUDA out of memory")
    status, body = embed(base, {"input": "a"})
    assert status == 503 and body["error"]["type"] == "server_error"
    engine.backend.fail = ValueError("boom")
    status, body = embed(base, {"input": "a"})
    assert status == 500 and "boom" in body["error"]["message"]


def test_keep_alive_serves_many_requests_on_one_connection(svc):
    _, base = svc
    conn = http.client.HTTPConnection(base.split("//")[1], timeout=5)
    for text in ("a", "b", "c"):
        status, body = call(base, "POST", "/v1/embeddings", {"model": "bge-m3", "input": text}, B, conn=conn)
        assert status == 200 and body["data"][0]["embedding"] == vector_of(text)
    # an error that leaves the body unread closes the connection instead of reading garbage next
    assert call(base, "POST", "/v1/embeddings", {"input": "a"}, {}, conn=conn)[0] == 401


def test_model_reloads_after_idle_unload(svc):
    engine, base = svc
    engine.s.idle_unload_s = 0.01
    time.sleep(0.05)
    engine.unload_if_idle()
    assert not engine.backend.loaded
    assert embed(base, {"input": "a"})[0] == 200
    assert engine.backend.loaded and engine.backend.loads == 2


def test_short_request_gets_the_gpu_before_a_long_one_waiting():
    turns = emb.Turns()
    order = []
    turns.acquire(short=False)  # a long request's sub-batch is on the GPU

    def wait(name, short):
        turns.acquire(short)
        order.append(name)
        turns.release()

    bulk = threading.Thread(target=wait, args=("bulk", False))
    bulk.start()
    time.sleep(0.05)
    query = threading.Thread(target=wait, args=("query", True))
    query.start()
    time.sleep(0.05)
    turns.release()
    bulk.join(2)
    query.join(2)
    assert order == ["query", "bulk"]


def test_settings_from_env(monkeypatch):
    monkeypatch.setenv("EMBEDDINGS_KEYS", "indexer:a, backend:b:c")
    monkeypatch.setenv("EMBEDDINGS_DEVICE", "cuda")
    s = emb.Settings.from_env()
    assert s.keys == {"indexer": "a", "backend": "b:c"}
    assert (s.port, s.dtype, s.max_items, s.max_tokens, s.idle_unload_s) == (8767, "float16", 256, 1024, 0)
    monkeypatch.setenv("EMBEDDINGS_DEVICE", "cpu")
    assert emb.Settings.from_env().dtype == "float32"


# ---------- the API's proxies

class FakeQdrant(BaseHTTPRequestHandler):
    seen = []
    delay = 0.0

    def log_message(self, *args):
        pass

    def _answer(self):
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        FakeQdrant.seen.append((self.command, self.path, self.headers.get("api-key"), body))
        time.sleep(FakeQdrant.delay)
        if "missing" in self.path:
            code, data = 404, {"status": {"error": "Not found: Collection `missing` doesn't exist!"}}
        else:
            code, data = 200, {"result": {"points": []}, "status": "ok", "time": 0.001}
        out = json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    do_GET = do_POST = _answer


@pytest.fixture
def qdrant():
    FakeQdrant.seen, FakeQdrant.delay = [], 0.0
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeQdrant)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


@pytest.fixture
def proxied(client, api_config, monkeypatch, svc, qdrant):
    _, base = svc
    monkeypatch.setattr(api_config, "EMBEDDINGS_URL", base)
    monkeypatch.setattr(api_config, "EMBEDDINGS_KEY", "be-key")
    monkeypatch.setattr(api_config, "QDRANT_URL", qdrant)
    monkeypatch.setattr(api_config, "QDRANT_KEY", "q-key")
    monkeypatch.setattr(api_config, "QDRANT_COLLECTIONS", ["archive_chunks", "archive_chunks_trial"])
    return client


def test_proxy_embeddings_with_the_servers_upstream_key(proxied):
    r = proxied.post("/v1/embeddings", headers=H, json={"model": "bge-m3", "input": ["a", "a b"]})
    assert r.status_code == 200
    assert [d["embedding"] for d in r.json()["data"]] == [vector_of("a"), vector_of("a b")]
    assert r.headers["Server-Timing"].startswith("upstream;dur=")
    r = proxied.get("/v1/models", headers={"Authorization": "Bearer " + H["X-API-Key"]})
    assert r.status_code == 200 and r.json()["data"][0]["id"] == "BAAI/bge-m3@5617a9f6"


def test_proxy_passes_upstream_errors_through(proxied):
    r = proxied.post("/v1/embeddings", headers=H, json={"model": "bge-m3", "input": "a b c d e"})
    assert r.status_code == 400 and r.json()["error"]["code"] == "input_too_long"


def test_proxy_needs_a_service_key_not_a_user(proxied, oidc):  # noqa: F811
    assert proxied.post("/v1/embeddings", json={"model": "bge-m3", "input": "a"}).status_code == 401
    assert proxied.post("/v1/embeddings", headers=token("u1"), json={"input": "a"}).status_code == 403
    assert proxied.get("/qdrant/collections/archive_chunks", headers=token("u1")).status_code == 403


def test_proxy_errors_are_openai_shaped_on_v1(proxied, api_config, monkeypatch):
    monkeypatch.setattr(api_config, "EMBEDDINGS_URL", "")
    r = proxied.post("/v1/embeddings", headers=H, json={"input": "a"})
    assert r.status_code == 503 and r.json()["error"]["type"] == "server_error"
    monkeypatch.setattr(api_config, "EMBEDDINGS_URL", "http://127.0.0.1:9")
    r = proxied.post("/v1/embeddings", headers=H, json={"input": "a"})
    assert r.status_code == 502 and r.json()["error"]["code"] == "upstream"
    assert "Server-Timing" in r.headers


def test_qdrant_query_is_passed_as_is_with_the_qdrant_key(proxied):
    query = {"query": [0.1, 0.2], "group_by": "unit_uid", "group_size": 2, "limit": 20,
             "filter": {"must": [{"key": "language", "match": {"value": "he"}}]},
             "params": {"quantization": {"rescore": True, "oversampling": 2.0}}}
    r = proxied.post("/qdrant/collections/archive_chunks/points/query/groups", headers=H, json=query)
    assert r.status_code == 200 and r.json()["status"] == "ok"
    method, path, key, body = FakeQdrant.seen[-1]
    assert (method, path, key) == ("POST", "/collections/archive_chunks/points/query/groups", "q-key")
    assert json.loads(body) == query
    assert proxied.post("/qdrant/collections/archive_chunks_trial/points/query", headers=H,
                        json={"query": [0.1]}).status_code == 200
    assert FakeQdrant.seen[-1][1] == "/collections/archive_chunks_trial/points/query"
    r = proxied.get("/qdrant/collections/archive_chunks", headers=H)
    assert r.status_code == 200 and FakeQdrant.seen[-1][:2] == ("GET", "/collections/archive_chunks")
    assert "Server-Timing" in r.headers


def test_qdrant_errors_pass_through(proxied, api_config, monkeypatch):
    monkeypatch.setattr(api_config, "QDRANT_COLLECTIONS", ["missing"])
    r = proxied.get("/qdrant/collections/missing", headers=H)
    assert r.status_code == 404 and "doesn't exist" in r.json()["status"]["error"]


def test_qdrant_only_open_collections_and_read_routes(proxied):
    n = len(FakeQdrant.seen)
    assert proxied.post("/qdrant/collections/secret/points/query", headers=H, json={}).status_code == 403
    assert proxied.get("/qdrant/collections/secret", headers=H).status_code == 403
    for body in ({"query": [0.1], "lookup_from": {"collection": "secret", "vector": "v"}},
                 {"query": [0.1], "with_lookup": "secret"},
                 {"prefetch": [{"query": [0.1], "prefetch": {"lookup_from": {"collection": "secret"}}}]},
                 {"query": [0.1], "with_lookup": {"collection": "secret", "with_payload": True}}):
        r = proxied.post("/qdrant/collections/archive_chunks/points/query", headers=H, json=body)
        assert r.status_code == 403, body
    assert proxied.put("/qdrant/collections/archive_chunks/points", headers=H, json={}).status_code in (404, 405)
    assert proxied.delete("/qdrant/collections/archive_chunks", headers=H).status_code == 405
    assert proxied.post("/qdrant/collections/archive_chunks/points/delete", headers=H, json={}).status_code == 404
    assert proxied.get("/qdrant/collections", headers=H).status_code == 404
    assert len(FakeQdrant.seen) == n  # nothing reached Qdrant
    ok = {"query": [0.1], "with_lookup": {"collection": "archive_chunks_trial"}}
    assert proxied.post("/qdrant/collections/archive_chunks/points/query", headers=H, json=ok).status_code == 200


def test_qdrant_timeout_is_504(proxied, api_config, monkeypatch):
    monkeypatch.setattr(api_config, "QDRANT_TIMEOUT", 0.2)
    FakeQdrant.delay = 1.0
    r = proxied.get("/qdrant/collections/archive_chunks", headers=H)
    assert r.status_code == 504 and "detail" in r.json()
