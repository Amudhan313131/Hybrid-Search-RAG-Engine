"""Sends many requests to a language model at once, and accepts only a complete set of replies."""

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from hybridsearch.rag.llm import LanguageModelError


class Incomplete(Exception):
    pass


def in_parallel(work: Callable[[Any], Any], items: Sequence[Any], threads: int = 8) -> list[Any]:
    """The results in the order of the items, or Incomplete if the model failed on any of them.

    A failed request must never become a result. It has no answer text, just like a refusal, so
    it would count as a correct refusal for a question that cannot be answered.

    All items are tried before giving up. With CachedModel, the next run only asks what is missing.
    """

    def attempt(item: Any) -> Any:
        try:
            return work(item)
        except LanguageModelError as error:
            return error

    results = []
    with ThreadPoolExecutor(threads) as pool:
        for result in pool.map(attempt, items):
            results.append(result)
            print(f"  {len(results)} of {len(items)}", end="\r", flush=True)
    failed = [r for r in results if isinstance(r, LanguageModelError)]
    if failed:
        raise Incomplete(
            f"{len(failed)} of {len(items)} requests failed, so there is no result. "
            f"Run the same command again. The first: {failed[0]}"
        )
    return results
