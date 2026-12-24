"""
Request guard for the public API: key check, rate limits, metrics and failure logging.
Authored and engineered by Manish Kumar Desireddi.
"""

from collections import OrderedDict
from typing import Dict, Optional, Tuple
import hmac
import json
import logging
import math
import time
import uuid

from prometheus_client import Counter, Histogram

logger = logging.getLogger("cascade_eta.http")

# Uptime checks must work without a key and must not be throttled.
OPEN_PATHS = frozenset({"/health", "/api/health"})
MAX_TRACKED_CLIENTS = 10_000
SLOW_REQUEST_SECONDS = 2.0
# Ceiling for all clients together, as a multiple of one client's limit. Without an API key the
# client address comes from a forwarded header that a caller can vary, so this bounds total load.
GLOBAL_LIMIT_FACTOR = 5

REQUESTS = Counter("cascade_eta_requests_total", "HTTP requests", ["method", "route", "status"])
LATENCY = Histogram(
    "cascade_eta_request_seconds", "HTTP request latency", ["route"],
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0),
)
REJECTED = Counter("cascade_eta_rejected_total", "Requests refused before reaching the API", ["reason"])


class TokenBuckets:
    """Per-key token buckets; the least recently seen key is dropped once the table is full."""

    def __init__(self, per_minute: float, burst: Optional[float] = None, max_keys: int = MAX_TRACKED_CLIENTS):
        self.rate = per_minute / 60.0
        self.burst = burst if burst is not None else max(1.0, per_minute / 4.0)
        self.max_keys = max_keys
        self._buckets: "OrderedDict[str, Tuple[float, float]]" = OrderedDict()

    def wait_for(self, key: str, now: float) -> float:
        """Take one token; returns 0 when allowed, else the seconds until the next one."""
        tokens, seen = self._buckets.pop(key, (self.burst, now))
        tokens = min(self.burst, tokens + (now - seen) * self.rate)
        wait = 0.0 if tokens >= 1.0 else (1.0 - tokens) / self.rate
        self._buckets[key] = (tokens if wait else tokens - 1.0, now)
        if len(self._buckets) > self.max_keys:
            self._buckets.popitem(last=False)
        return wait


class ApiGuardMiddleware:
    """Plain ASGI so that it adds no task or body buffering per request."""

    def __init__(self, app, api_key: Optional[str], per_minute: int, simulate_per_minute: int):
        self.app = app
        self.api_key = api_key.encode() if api_key else None
        self.reads = TokenBuckets(per_minute) if per_minute > 0 else None
        self.simulations = TokenBuckets(simulate_per_minute) if simulate_per_minute > 0 else None
        self.total = TokenBuckets(per_minute * GLOBAL_LIMIT_FACTOR, max_keys=1) if per_minute > 0 else None

    def _has_key(self, headers: Dict[bytes, bytes]) -> bool:
        return self.api_key is not None and hmac.compare_digest(headers.get(b"x-api-key", b""), self.api_key)

    def _client(self, scope, headers: Dict[bytes, bytes]) -> str:
        # Only our own proxy holds the key, so only then is the address it reports trusted.
        if self._has_key(headers) and b"x-client-ip" in headers:
            return headers[b"x-client-ip"].decode("latin-1")
        return scope["client"][0] if scope.get("client") else "unknown"

    def _refusal(self, scope) -> Optional[Tuple[int, str, Dict[str, str]]]:
        path = scope["path"]
        if scope["method"] == "OPTIONS" or path in OPEN_PATHS or not path.startswith(("/api/", "/metrics")):
            return None
        headers = dict(scope["headers"])
        if self.api_key is not None and not self._has_key(headers):
            REJECTED.labels("unauthorized").inc()
            return 401, "A valid X-API-Key header is required.", {}
        if self.reads is None:
            return None
        client, now = self._client(scope, headers), time.monotonic()
        wait = self.reads.wait_for(client, now)
        if not wait and self.simulations is not None and path.endswith("/simulate"):
            wait = self.simulations.wait_for(client, now)
        # Checked last so that refused callers cannot use up everyone's share.
        if not wait:
            wait = self.total.wait_for("all", now)
        if not wait:
            return None
        REJECTED.labels("rate_limited").inc()
        seconds = max(1, math.ceil(wait))
        return 429, f"Too many requests. Try again in {seconds}s.", {"retry-after": str(seconds)}

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        started = time.perf_counter()
        request_id = uuid.uuid4().hex[:12]
        status_code = 0

        async def tracked_send(message):
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
                message = {**message, "headers": [*message["headers"], (b"x-request-id", request_id.encode())]}
            await send(message)

        async def respond(code: int, detail: str, extra: Dict[str, str]):
            body = json.dumps({"detail": detail, "request_id": request_id}).encode()
            headers = {"content-type": "application/json", "content-length": str(len(body)), **extra}
            await tracked_send({
                "type": "http.response.start", "status": code,
                "headers": [(k.encode(), v.encode()) for k, v in headers.items()],
            })
            await tracked_send({"type": "http.response.body", "body": body})

        refusal = self._refusal(scope)
        if refusal is not None:
            await respond(*refusal)
        else:
            try:
                await self.app(scope, receive, tracked_send)
            except Exception:
                logger.exception("request failed id=%s %s %s", request_id, scope["method"], scope["path"])
                if status_code:
                    raise
                await respond(500, "Internal error. Quote the request id when reporting it.", {})

        elapsed = time.perf_counter() - started
        # The route template keeps label cardinality fixed; raw paths would add one per shipment.
        route = getattr(scope.get("route"), "path", None) or ("refused" if refusal else "unmatched")
        REQUESTS.labels(scope["method"], route, str(status_code)).inc()
        LATENCY.labels(route).observe(elapsed)
        level = logging.WARNING if elapsed > SLOW_REQUEST_SECONDS else logging.DEBUG
        logger.log(
            level, "id=%s %s %s status=%d ms=%.0f", request_id, scope["method"], scope["path"], status_code, elapsed * 1e3
        )
