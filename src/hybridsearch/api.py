"""The search API. `hybridsearch serve` runs it.

Searching is CPU work, so only a few searches run at once and the rest wait in line. When the
line is full, new requests get a 503 at once. Without that limit an overloaded server accepts
everything, and every request gets slower until all of them time out.
"""

import gc
import time
from collections.abc import Callable
from contextlib import asynccontextmanager
from typing import Annotated

from anyio import CapacityLimiter, to_thread
from fastapi import FastAPI, HTTPException, Query, Request
from pydantic import BaseModel, StringConstraints

from hybridsearch.hybrid import HybridSearch

QueryText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)]


class SearchResult(BaseModel):
    rank: int
    product_id: str
    title: str
    brand: str | None
    color: str | None


class SearchResponse(BaseModel):
    query: str
    results: list[SearchResult]
    took_ms: dict[str, float]


def create_app(load: Callable[[], HybridSearch], parallel: int, max_waiting: int = 32) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        engine = await to_thread.run_sync(load)
        # Compiles the Numba code, so the first real request does not wait for it.
        await to_thread.run_sync(engine.search, "warm up")
        # Keep Python's garbage collector from scanning everything just loaded, which would
        # stall a request every so often (bug diary 6).
        gc.collect()
        gc.freeze()
        app.state.engine = engine
        app.state.limiter = CapacityLimiter(parallel)
        yield

    app = FastAPI(title="Hybrid product search", lifespan=lifespan)

    @app.get("/health")
    async def health() -> dict[str, str]:
        """Answers only once the indexes are loaded, because startup waits for them."""
        return {"status": "ok"}

    @app.get("/search")
    async def search(
        request: Request,
        q: Annotated[QueryText, Query(description="What to search for")],
        k: Annotated[int, Query(ge=1, le=100, description="How many results")] = 10,
        rerank: Annotated[bool, Query(description="Off is faster and less accurate")] = True,
    ) -> SearchResponse:
        limiter: CapacityLimiter = request.app.state.limiter
        if limiter.statistics().tasks_waiting >= max_waiting:
            raise HTTPException(503, "Too many searches waiting", headers={"Retry-After": "1"})
        arrived = time.perf_counter()
        products, took = await to_thread.run_sync(
            request.app.state.engine.search, q, k, rerank, limiter=limiter
        )
        total = (time.perf_counter() - arrived) * 1000
        took = {"wait": total - sum(took.values()), **took, "total": total}
        return SearchResponse(
            query=q,
            results=[
                SearchResult(
                    rank=rank,
                    product_id=p.product_id,
                    title=p.title,
                    brand=p.brand,
                    color=p.color,
                )
                for rank, p in enumerate(products, 1)
            ],
            took_ms={step: round(ms, 1) for step, ms in took.items()},
        )

    return app
