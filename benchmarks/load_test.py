"""Latency of a running search API under load, on dev queries.

Two measurements:

  capacity   8 clients that each send the next request as soon as the last one is answered.
             This shows the most the server can do.
  by rate    requests arrive at random moments at a fixed average rate, whether or not earlier
             ones have been answered, as real users do. Latency counts from the moment a
             request was due, so time spent waiting in line is included.

Start the server first, for example with `docker compose up`. The load generator runs on the
same machine and takes some of its CPU. Adds an entry to benchmarks/results/load_test.json.
"""

import argparse
import asyncio
import json
import os
import re
import time
from pathlib import Path

import httpx
import numpy as np

from hybridsearch.evaluation.product_queries import dev_queries, load_queries

OUTPUT = Path(__file__).parent / "results/load_test.json"
CLIENTS = 8


class Client:
    def __init__(self, http: httpx.AsyncClient, queries: list[str], params: dict):
        self._http, self._queries, self._params = http, queries, params

    async def send(self, number: int, due: float) -> tuple[int, float]:
        """Status code and seconds since the request was due."""
        query = self._queries[number % len(self._queries)]
        response = await self._http.get("/search", params={"q": query, **self._params})
        return response.status_code, time.perf_counter() - due


async def capacity(client: Client, requests: int) -> float:
    """Requests answered per second."""
    numbers = iter(range(requests))

    async def work() -> None:
        for number in numbers:
            status, _ = await client.send(number, time.perf_counter())
            assert status == 200

    start = time.perf_counter()
    await asyncio.gather(*(work() for _ in range(CLIENTS)))
    return requests / (time.perf_counter() - start)


async def at_rate(client: Client, rate: float, requests: int) -> dict:
    gaps = np.random.default_rng(0).exponential(1 / rate, requests)
    start = time.perf_counter()

    async def one(number: int, due: float) -> tuple[int, float]:
        await asyncio.sleep(max(0, due - time.perf_counter()))
        return await client.send(number, due)

    due = start + np.cumsum(gaps)
    replies = await asyncio.gather(*(one(i, t) for i, t in enumerate(due)))
    ms = [seconds * 1000 for status, seconds in replies if status == 200]
    return {
        "requests_per_second": rate,
        "requests": requests,
        "refused": sum(status == 503 for status, _ in replies),
        "failed": sum(status not in (200, 503) for status, _ in replies),
        "p50_ms": round(float(np.percentile(ms, 50)), 1),
        "p99_ms": round(float(np.percentile(ms, 99)), 1),
    }


async def run(args: argparse.Namespace, queries: list[str]) -> dict:
    limits = httpx.Limits(max_connections=None)
    async with httpx.AsyncClient(
        base_url=args.url, timeout=60, limits=limits, trust_env=False
    ) as http:
        client = Client(http, queries, {"rerank": not args.no_rerank})
        for number in range(20):  # warm up
            await client.send(number, 0)
        result = {"capacity_per_second": round(await capacity(client, args.requests), 2)}
        print(json.dumps(result), flush=True)
        result["by_rate"] = []
        for rate in args.rates:
            result["by_rate"].append(await at_rate(client, rate, args.requests))
            print(json.dumps(result["by_rate"][-1]), flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", help="what to call this run in the results")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--rates", type=float, nargs="*", default=[])
    parser.add_argument("--requests", type=int, default=500, help="for each measurement")
    parser.add_argument("--no-rerank", action="store_true")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--index-dir", type=Path, default=Path("artifacts/bm25"))
    args = parser.parse_args()

    external_ids = json.loads((args.index_dir / "external_ids.json").read_text())
    dev = dev_queries(load_queries(args.raw_dir, "train", external_ids))
    cpu = re.search(r"model name\s*: (.*)", Path("/proc/cpuinfo").read_text())[1]
    result = {"cpu": cpu, "cores": os.cpu_count()} | asyncio.run(run(args, [q.text for q in dev]))

    results = json.loads(OUTPUT.read_text()) if OUTPUT.exists() else {}
    results[args.name] = result
    OUTPUT.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
