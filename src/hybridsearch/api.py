"""The API: product search, and questions about company filings. `hybridsearch serve` runs it.

Searching is CPU work, so only a few searches run at once and the rest wait in line. When the
line is full, new requests get a 503 at once. Without that limit an overloaded server accepts
everything, and every request gets slower until all of them time out.

A question about filings is a search, which waits in the same line, and then a call to a language
model, which takes seconds but no CPU. So those calls have a limit of their own.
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
from hybridsearch.rag.answer import Answerer
from hybridsearch.rag.llm import LanguageModelError

QuestionText = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)
]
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


class Question(BaseModel):
    question: QuestionText


class CitedPassage(BaseModel):
    filing: str
    page: int  # as a PDF reader counts, from 1
    quote: str


class AnswerResponse(BaseModel):
    question: str
    answer: str | None  # null if the filings do not support an answer
    reason: str | None  # why there is no answer
    citations: list[CitedPassage]
    model: str
    cost_usd: float
    took_ms: dict[str, float]


def create_app(
    load: Callable[[], HybridSearch],
    parallel: int,
    max_waiting: int = 32,
    load_answerer: Callable[[], Answerer] | None = None,
    parallel_answers: int = 8,
) -> FastAPI:
    """Without `load_answerer` there is no language model, and /ask says so."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        engine = await to_thread.run_sync(load)
        # Compiles the Numba code, so the first real request does not wait for it.
        await to_thread.run_sync(engine.search, "warm up")
        if load_answerer:
            app.state.answerer = await to_thread.run_sync(load_answerer)
            await to_thread.run_sync(app.state.answerer.sources, "warm up 2022")
        # Keep Python's garbage collector from scanning everything just loaded, which would
        # stall a request every so often (bug diary 6).
        gc.collect()
        gc.freeze()
        app.state.engine = engine
        app.state.limiter = CapacityLimiter(parallel)
        app.state.answer_limiter = CapacityLimiter(parallel_answers)
        yield

    def refuse_if_full(limiter: CapacityLimiter) -> CapacityLimiter:
        if limiter.statistics().tasks_waiting >= max_waiting:
            raise HTTPException(503, "Too many requests waiting", headers={"Retry-After": "1"})
        return limiter

    app = FastAPI(title="Hybrid search and cited answers", lifespan=lifespan)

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
        limiter = refuse_if_full(request.app.state.limiter)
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

    @app.post("/ask")
    async def ask(request: Request, body: Question) -> AnswerResponse:
        """Answers from the filings, with quotes that were checked against the page."""
        if load_answerer is None:
            raise HTTPException(503, "No language model: start the service with ANTHROPIC_API_KEY")
        state = request.app.state
        refuse_if_full(state.answer_limiter)
        limiter = refuse_if_full(state.limiter)
        arrived = time.perf_counter()
        sources = await to_thread.run_sync(state.answerer.sources, body.question, limiter=limiter)
        found = time.perf_counter()
        try:
            answer = await to_thread.run_sync(
                state.answerer.answer, body.question, sources, limiter=state.answer_limiter
            )
        except LanguageModelError as error:
            raise HTTPException(502, f"The language model failed: {error}") from error
        done = time.perf_counter()
        took = {"search": found - arrived, "answer": done - found, "total": done - arrived}
        return AnswerResponse(
            question=body.question,
            answer=answer.text,
            reason=answer.reason,
            citations=[
                CitedPassage(filing=c.doc_id, page=c.page + 1, quote=c.quote)
                for c in answer.citations
            ],
            model=state.answerer.model_name,
            cost_usd=answer.reply.cost_usd if answer.reply else 0,
            took_ms={step: round(1000 * seconds, 1) for step, seconds in took.items()},
        )

    return app
