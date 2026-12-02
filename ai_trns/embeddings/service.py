"""
Embeddings service: text -> dense vectors (BAAI/bge-m3 by default) over an OpenAI-compatible HTTP API, for semantic
search (archive-backend: its indexer and its queries must use this one service, so the index and the queries are
encoded the same way). Runs on the GPU host (`stt`) in its own conda env (torch, sentence-transformers); this module
itself is stdlib only, the heavy imports happen when the model loads.

    POST /v1/embeddings  {"input": str | [str], "model": "bge-m3", "encoding_format": "float" | "base64",
                          "truncate": false}
      header Authorization: Bearer <key>  or  X-API-Key: <key>
      -> {"object": "list", "data": [{"object": "embedding", "index": i, "embedding": [...]}],
          "model": "BAAI/bge-m3@<revision[:8]>", "usage": {"prompt_tokens": n, "total_tokens": n}}
    GET /v1/models  (key) -> the one model
    GET /health     (no key) -> {"status", "loaded", "model", "revision", "dtype", "device", "dim", "max_tokens", ...}

Vectors are L2-normalized; base64 is little-endian float32, as OpenAI does it. Inputs over the limits are a 400, never
silently cut (unless the request says "truncate": true). Errors are OpenAI-shaped: {"error": {"message", "type", "code"}}.

The GPU does one sub-batch (EMBEDDINGS_BATCH_SIZE inputs, sorted by length) at a time, and a waiting short request
(<= EMBEDDINGS_PRIORITY_ITEMS inputs: a search query) gets the next turn before a long request's next sub-batch, so a
query waits at most one sub-batch while an indexer sends big batches.

Settings: EMBEDDINGS_KEYS ("name:key,name:key", required), EMBEDDINGS_HOST / EMBEDDINGS_PORT (0.0.0.0:8767),
EMBEDDINGS_MODEL (BAAI/bge-m3), EMBEDDINGS_REVISION (HF commit; empty = what the local cache's main points to),
EMBEDDINGS_DEVICE (cuda), EMBEDDINGS_DTYPE (float16 on cuda, float32 on cpu), EMBEDDINGS_BATCH_SIZE (16),
EMBEDDINGS_MAX_ITEMS (256), EMBEDDINGS_MAX_TOKENS (1024), EMBEDDINGS_MAX_BODY_MB (16), EMBEDDINGS_PRIORITY_ITEMS (4),
EMBEDDINGS_IDLE_UNLOAD_S (0 = never). The weights are only read from the local Hugging Face cache, never downloaded.
Run: python -m ai_trns.embeddings.service
"""
import base64
import gc
import hmac
import json
import logging
import os
import struct
import sys
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional

log = logging.getLogger("ai-trns.embeddings")


@dataclass
class Settings:
    keys: dict = field(default_factory=dict)
    host: str = "0.0.0.0"
    port: int = 8767
    model: str = "BAAI/bge-m3"
    revision: str = ""
    device: str = "cuda"
    dtype: str = ""
    batch_size: int = 16
    max_items: int = 256
    max_tokens: int = 1024
    max_body_mb: float = 16
    priority_items: int = 4
    idle_unload_s: float = 0

    def __post_init__(self):
        if not self.dtype:
            self.dtype = "float16" if self.device.startswith("cuda") else "float32"

    @classmethod
    def from_env(cls) -> "Settings":
        env = os.environ.get
        keys = dict(item.strip().split(":", 1) for item in env("EMBEDDINGS_KEYS", "").split(",") if item.strip())
        return cls(keys=keys, host=env("EMBEDDINGS_HOST", "0.0.0.0"), port=int(env("EMBEDDINGS_PORT", "8767")),
                   model=env("EMBEDDINGS_MODEL", "BAAI/bge-m3"), revision=env("EMBEDDINGS_REVISION", ""),
                   device=env("EMBEDDINGS_DEVICE", "cuda"), dtype=env("EMBEDDINGS_DTYPE", ""),
                   batch_size=int(env("EMBEDDINGS_BATCH_SIZE", "16")), max_items=int(env("EMBEDDINGS_MAX_ITEMS", "256")),
                   max_tokens=int(env("EMBEDDINGS_MAX_TOKENS", "1024")),
                   max_body_mb=float(env("EMBEDDINGS_MAX_BODY_MB", "16")),
                   priority_items=int(env("EMBEDDINGS_PRIORITY_ITEMS", "4")),
                   idle_unload_s=float(env("EMBEDDINGS_IDLE_UNLOAD_S", "0")))


class SentenceTransformersBackend:
    """The real model. Tokenizer and model come from the local HF cache at a fixed revision"""

    def __init__(self, s: Settings):
        self.s = s
        self.path, self.revision = self._snapshot()
        from transformers import AutoTokenizer
        # the fast tokenizer is not safe to share between threads; a query has its own, so it does not wait
        # while a 256-chunk batch is counted
        self.tokenizers = {short: (AutoTokenizer.from_pretrained(self.path), threading.Lock())
                           for short in (True, False)}
        self.model = None
        self.dim = None

    def _snapshot(self):
        from huggingface_hub import snapshot_download
        path = snapshot_download(self.s.model, revision=self.s.revision or None, local_files_only=True)
        return path, os.path.basename(os.path.normpath(path))

    def count_tokens(self, texts: list, short: bool = False) -> list:
        tokenizer, lock = self.tokenizers[short]
        with lock:
            ids = tokenizer(texts, add_special_tokens=True, truncation=False)["input_ids"]
        return [len(x) for x in ids]

    def load(self):
        import torch
        from sentence_transformers import SentenceTransformer
        t0 = time.time()
        # cast on the CPU, then move: the GPU never holds the float32 copy (its cache would keep ~1.5 GB)
        model = SentenceTransformer(self.path, device="cpu")
        if self.s.dtype in ("float16", "bfloat16"):
            model.to(getattr(torch, self.s.dtype))
        model.to(self.s.device)
        model.max_seq_length = self.s.max_tokens
        model.eval()
        self.model = model
        dim = getattr(model, "get_embedding_dimension", None) or model.get_sentence_embedding_dimension
        self.dim = dim()
        log.info("model %s@%s loaded in %.1f s (%s, %s, dim %d)", self.s.model, self.revision, time.time() - t0,
                 self.s.device, self.s.dtype, self.dim)

    def unload(self):
        self.model = None
        gc.collect()
        if "torch" in sys.modules and sys.modules["torch"].cuda.is_available():
            sys.modules["torch"].cuda.empty_cache()

    @property
    def loaded(self) -> bool:
        return self.model is not None

    def encode(self, texts: list) -> list:
        """Normalized float32 vectors, one list per text"""
        import numpy as np
        vectors = self.model.encode(texts, batch_size=len(texts), normalize_embeddings=True, convert_to_numpy=True,
                                    show_progress_bar=False)
        return np.asarray(vectors, dtype=np.float32).tolist()


class Turns:
    """The GPU, one holder at a time; a waiting short request goes before a long one"""

    def __init__(self):
        self._cond = threading.Condition()
        self._busy = False
        self._short_waiting = 0

    def acquire(self, short: bool):
        with self._cond:
            if short:
                self._short_waiting += 1
                try:
                    self._cond.wait_for(lambda: not self._busy)
                finally:
                    self._short_waiting -= 1
            else:
                self._cond.wait_for(lambda: not self._busy and not self._short_waiting)
            self._busy = True

    def release(self):
        with self._cond:
            self._busy = False
            self._cond.notify_all()


class ApiError(Exception):
    def __init__(self, status: int, message: str, type_: str = "invalid_request_error", code: Optional[str] = None):
        super().__init__(message)
        self.status, self.message, self.type, self.code = status, message, type_, code

    def body(self) -> dict:
        return {"error": {"message": self.message, "type": self.type, "param": None, "code": self.code}}


class Engine:
    """Request checks, the turns on the GPU and the response; the backend does the model work"""

    def __init__(self, s: Settings, backend):
        self.s = s
        self.backend = backend
        self.turns = Turns()
        self.last_used = time.time()
        self.names = {s.model.lower(), s.model.rsplit("/", 1)[-1].lower()}

    @property
    def model_id(self) -> str:
        rev = self.backend.revision
        return f"{self.s.model}@{rev[:8]}" if rev else self.s.model

    def _check_model(self, name):
        if not isinstance(name, str):
            raise ApiError(400, "model is required", code="model_not_found")
        base, _, rev = name.partition("@")
        if base.lower() not in self.names or (rev and not self.backend.revision.startswith(rev)):
            raise ApiError(400, f"model {name!r} is not served here; this is {self.model_id}",
                           code="model_not_found")

    def _inputs(self, req: dict) -> list:
        texts = req.get("input")
        if isinstance(texts, str):
            texts = [texts]
        if not isinstance(texts, list) or not texts:
            raise ApiError(400, "input must be a non-empty string or array of strings", code="invalid_input")
        if len(texts) > self.s.max_items:
            raise ApiError(400, f"{len(texts)} inputs, at most {self.s.max_items} per request", code="too_many_inputs")
        for i, t in enumerate(texts):
            if not isinstance(t, str):
                raise ApiError(400, f"input[{i}] is not a string (token arrays are not supported)",
                               code="invalid_input")
            if not t.strip():
                raise ApiError(400, f"input[{i}] is empty", code="invalid_input")
        return texts

    def embed(self, req: dict) -> dict:
        if not isinstance(req, dict):
            raise ApiError(400, "expected a JSON object")
        self._check_model(req.get("model"))
        fmt = req.get("encoding_format") or "float"
        if fmt not in ("float", "base64"):
            raise ApiError(400, "encoding_format must be float or base64", code="invalid_encoding_format")
        truncate = req.get("truncate", False)
        if not isinstance(truncate, bool):
            raise ApiError(400, "truncate must be true or false")
        texts = self._inputs(req)
        dim = req.get("dimensions")
        if dim is not None and dim != self.dim:
            raise ApiError(400, f"dimensions: only {self.dim} (the model's)", code="invalid_dimensions")

        short = len(texts) <= self.s.priority_items
        counts = self.backend.count_tokens(texts, short)
        for i, n in enumerate(counts):
            if n > self.s.max_tokens and not truncate:
                raise ApiError(400, f"input[{i}] has {n} tokens, at most {self.s.max_tokens} "
                                    f"(or send \"truncate\": true)", code="input_too_long")
        tokens = sum(min(n, self.s.max_tokens) for n in counts)

        order = sorted(range(len(texts)), key=lambda i: -counts[i])
        vectors = [None] * len(texts)
        t0 = time.time()
        for start in range(0, len(order), self.s.batch_size):
            part = order[start:start + self.s.batch_size]
            self.turns.acquire(short)
            try:
                if not self.backend.loaded:
                    self.backend.load()
                out = self._encode([texts[i] for i in part])
            finally:
                self.last_used = time.time()
                self.turns.release()
            for i, v in zip(part, out):
                vectors[i] = v
        log.info("%d inputs, %d tokens in %.3f s", len(texts), tokens, time.time() - t0)

        data = [{"object": "embedding", "index": i,
                 "embedding": base64.b64encode(struct.pack(f"<{len(v)}f", *v)).decode("ascii") if fmt == "base64"
                 else v}
                for i, v in enumerate(vectors)]
        return {"object": "list", "data": data, "model": self.model_id,
                "usage": {"prompt_tokens": tokens, "total_tokens": tokens}}

    def _encode(self, texts: list) -> list:
        try:
            return self.backend.encode(texts)
        except Exception as e:
            if type(e).__name__ == "OutOfMemoryError" or "out of memory" in str(e).lower():
                gc.collect()
                if "torch" in sys.modules and sys.modules["torch"].cuda.is_available():
                    sys.modules["torch"].cuda.empty_cache()
                raise ApiError(503, "GPU out of memory, retry later", "server_error", "overloaded") from e
            raise

    @property
    def dim(self) -> Optional[int]:
        return self.backend.dim

    def models(self) -> dict:
        return {"object": "list",
                "data": [{"id": self.model_id, "object": "model", "created": 0, "owned_by": "ai-trns"}]}

    def health(self) -> dict:
        s = self.s
        return {"status": "ok", "loaded": self.backend.loaded, "model": s.model, "revision": self.backend.revision,
                "model_id": self.model_id, "dtype": s.dtype, "device": s.device, "dim": self.dim,
                "max_tokens": s.max_tokens, "max_items": s.max_items, "batch_size": s.batch_size}

    def unload_if_idle(self):
        if not self.s.idle_unload_s:
            return
        self.turns.acquire(False)
        try:
            if self.backend.loaded and time.time() - self.last_used > self.s.idle_unload_s:
                self.backend.unload()
                log.info("model unloaded after %.0f s idle", self.s.idle_unload_s)
        finally:
            self.turns.release()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"  # keep-alive: the indexer sends many requests
    engine: Engine = None  # set by make_server

    def log_message(self, fmt, *args):
        log.info("%s %s", self.address_string(), fmt % args)

    def _send(self, code: int, body: dict, close: bool = False):
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        if close:
            self.send_header("Connection", "close")
            self.close_connection = True
        self.end_headers()
        self.wfile.write(data)

    def _error(self, e: ApiError, close: bool = False):
        self._send(e.status, e.body(), close)

    def _caller(self) -> Optional[str]:
        auth = self.headers.get("Authorization", "")
        candidates = [self.headers.get("X-API-Key", "")]
        if auth.lower().startswith("bearer "):
            candidates.append(auth[7:].strip())
        for key in filter(None, candidates):
            for name, expected in self.engine.s.keys.items():
                if hmac.compare_digest(key.encode(), expected.encode()):
                    return name
        return None

    def do_GET(self):
        if self.path == "/health":
            return self._send(200, self.engine.health())
        if self.path == "/v1/models":
            if not self._caller():
                return self._error(ApiError(401, "invalid or missing API key", "authentication_error",
                                            "invalid_api_key"))
            return self._send(200, self.engine.models())
        self._error(ApiError(404, "not found", code="not_found"))

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        if self.path != "/v1/embeddings":
            return self._error(ApiError(404, "not found", code="not_found"), close=True)
        who = self._caller()
        if not who:
            return self._error(ApiError(401, "invalid or missing API key", "authentication_error",
                                        "invalid_api_key"), close=True)
        if length > self.engine.s.max_body_mb * 1024 * 1024:
            return self._error(ApiError(413, f"body over {self.engine.s.max_body_mb:g} MB", code="body_too_large"),
                               close=True)
        try:
            req = json.loads(self.rfile.read(length))
        except ValueError:
            return self._error(ApiError(400, "body is not JSON"))
        try:
            t0 = time.time()
            result = self.engine.embed(req)
            log.info("%s: %d inputs in %.3f s", who, len(result["data"]), time.time() - t0)
            self._send(200, result)
        except ApiError as e:
            log.info("%s: %d %s", who, e.status, e.message)
            self._error(e)
        except Exception as e:
            log.exception("embeddings failed")
            self._error(ApiError(500, f"{type(e).__name__}: {e}", "server_error", "internal_error"))


def make_server(engine: Engine, host: str, port: int) -> ThreadingHTTPServer:
    handler = type("BoundHandler", (Handler,), {"engine": engine})
    server = ThreadingHTTPServer((host, port), handler)
    server.daemon_threads = True
    return server


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    s = Settings.from_env()
    if not s.keys:
        raise SystemExit("EMBEDDINGS_KEYS is not set (name:key,name:key)")
    engine = Engine(s, SentenceTransformersBackend(s))
    engine.backend.load()  # queries are fast from the first one; a load takes 10-60 s

    def unloader():
        while True:
            time.sleep(30)
            engine.unload_if_idle()

    if s.idle_unload_s:
        threading.Thread(target=unloader, daemon=True).start()
    server = make_server(engine, s.host, s.port)
    log.info("embeddings service on %s:%d, %s, keys: %s", s.host, s.port, engine.model_id, ", ".join(s.keys))
    server.serve_forever()


if __name__ == "__main__":
    main()
