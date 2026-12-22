"""Private API for the story model.

On Vercel, the CDN serves the files in public/ and this app only answers /api. Locally, this app serves both.
"""

import os
import threading
import time
from collections import defaultdict, deque
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .model import StoryWriter
from .network import NetworkView

MAX_PROMPT_CHARS = 1000
MAX_PROMPT_TOKENS = 200
MAX_NEW_TOKENS = 256
MAX_TEMPERATURE = 1.5
MAX_REPETITION_PENALTY = 1.5
REQUESTS_PER_MINUTE = 30
MAX_CONCURRENT = 2

PUBLIC_DIR = Path(__file__).parent.parent / "public"
ON_VERCEL = "VERCEL" in os.environ

writer = StoryWriter()
network = NetworkView(writer)
NETWORK_DESCRIPTION = network.describe()
slots = threading.BoundedSemaphore(MAX_CONCURRENT)

# The docs pages are off so the API does not describe itself to visitors.
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(GZipMiddleware)


class StoryRequest(BaseModel):
    prompt: str = Field(max_length=MAX_PROMPT_CHARS)
    temperature: float = Field(default=0.3, ge=0, le=MAX_TEMPERATURE, allow_inf_nan=False)
    max_tokens: int = Field(default=128, ge=1, le=MAX_NEW_TOKENS)
    # 1 is off
    repetition_penalty: float = Field(default=1.2, ge=1, le=MAX_REPETITION_PENALTY, allow_inf_nan=False)


class RateLimiter:
    """Per-visitor sliding window, in memory.

    Vercel can run several copies of this app, each with its own counts, so this is only a backstop there.
    The real limit is the firewall rule described in the README.
    """

    def __init__(self, limit: int, window: float = 60):
        self.limit, self.window = limit, window
        self.hits: dict[str, deque[float]] = defaultdict(deque)
        self.lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        with self.lock:
            if len(self.hits) > 10_000:
                self.hits = defaultdict(
                    deque, {k: v for k, v in self.hits.items() if v and now - v[-1] < self.window}
                )
            hits = self.hits[key]
            while hits and now - hits[0] >= self.window:
                hits.popleft()
            if len(hits) >= self.limit:
                return False
            hits.append(now)
            return True


limiter = RateLimiter(REQUESTS_PER_MINUTE)


def visitor(request: Request) -> str:
    # Vercel sets this header itself and drops any value the visitor sends. Elsewhere it could be faked.
    if ON_VERCEL:
        return request.headers.get("x-forwarded-for", "unknown")
    return request.client.host if request.client else "unknown"


def error(status: int, message: str) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status)


@app.exception_handler(RequestValidationError)
async def invalid_request(_: Request, exc: RequestValidationError) -> JSONResponse:
    for problem in exc.errors():
        if "prompt" in problem["loc"] and problem["type"] == "string_too_long":
            return error(422, f"That prompt is too long. Keep it under {MAX_PROMPT_CHARS} characters.")
    return error(422, "That request wasn't valid.")


@app.exception_handler(Exception)
async def unexpected(_: Request, exc: Exception) -> JSONResponse:
    # Visitors get a generic message; the traceback goes only to the server log.
    return error(500, "Something went wrong on the server. Try again.")


# vercel.json sets the same headers on the files its CDN serves.
SECURITY_HEADERS = {
    "Content-Security-Policy": "default-src 'self'; frame-ancestors 'none'; base-uri 'none'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}


@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers.update(SECURITY_HEADERS)
    return response


@app.post("/api/story")
def write_story(body: StoryRequest, request: Request):
    if not limiter.allow(visitor(request)):
        return error(429, "That's a lot of requests. Wait a minute, then try again.")

    prompt_ids = writer.encode(body.prompt.strip())
    if not prompt_ids:
        return error(422, "Write a prompt first, even just a few words.")
    if len(prompt_ids) > MAX_PROMPT_TOKENS:
        return error(422, "That prompt is too long for the model. Try a few sentences.")

    if not slots.acquire(timeout=10):
        return error(503, "The server is busy. Try again in a moment.")
    try:
        steps = writer.steps(prompt_ids, body.max_tokens, body.temperature, body.repetition_penalty)
        tokens = [network.frame(step) for step in steps]
    finally:
        slots.release()
    return {
        "prompt": [network.text(token) for token in prompt_ids],
        "tokens": tokens,
        "cut_off": len(tokens) >= body.max_tokens,
    }


@app.get("/api/network")
def describe_network():
    return NETWORK_DESCRIPTION


if ON_VERCEL:

    @app.get("/")
    def home():
        return RedirectResponse("/index.html")  # only reached if the CDN doesn't answer "/" itself

else:
    app.mount("/", StaticFiles(directory=PUBLIC_DIR, html=True))
