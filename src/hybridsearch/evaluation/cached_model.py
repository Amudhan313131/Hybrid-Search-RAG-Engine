"""Keeps every reply of a language model on disk, and stops before spending too much."""

import hashlib
import json
import threading
from dataclasses import asdict
from pathlib import Path
from typing import Any

from hybridsearch.rag.llm import LanguageModel, Reply


class BudgetExceeded(Exception):
    pass


class CachedModel:
    """Repeating a benchmark costs nothing and gives the same result, because the same request to
    the same model returns the stored reply. Any change to a prompt is a new request.

    `budget_usd` limits everything ever paid for in this folder, not only this run. Requests
    already under way when it is reached still finish.
    """

    def __init__(self, model: LanguageModel, folder: Path, budget_usd: float):
        self.name = model.name
        self._model = model
        self._folder = folder
        self._budget = budget_usd
        self._lock = threading.Lock()
        folder.mkdir(parents=True, exist_ok=True)
        stored = (json.loads(path.read_text()) for path in folder.glob("*.json"))
        self.spent_usd = sum(reply["cost_usd"] for reply in stored)

    def reply(self, system: str, prompt: str, schema: dict[str, Any]) -> Reply:
        request = json.dumps([self.name, system, prompt, schema], sort_keys=True)
        path = self._folder / f"{hashlib.sha256(request.encode()).hexdigest()}.json"
        if path.exists():
            return Reply(**json.loads(path.read_text()))
        with self._lock:
            if self.spent_usd >= self._budget:
                raise BudgetExceeded(f"spent ${self.spent_usd:.2f} of ${self._budget:.2f}")
        reply = self._model.reply(system, prompt, schema)
        partial = path.with_suffix(".partial")
        partial.write_text(json.dumps(asdict(reply)))
        partial.replace(path)
        with self._lock:
            self.spent_usd += reply.cost_usd
        return reply
