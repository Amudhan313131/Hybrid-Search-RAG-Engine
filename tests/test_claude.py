import json
import time

import httpx2
import pytest

anthropic = pytest.importorskip("anthropic")

from hybridsearch.rag.claude import ANSWER_MODEL, PRICES, Claude  # noqa: E402
from hybridsearch.rag.llm import LanguageModelError  # noqa: E402

SCHEMA = {"type": "object", "properties": {}, "additionalProperties": False}


def claude(respond, retries=0):
    """The real client library, talking to a function instead of the internet."""
    requests = []

    def handle(request):
        requests.append(json.loads(request.content))
        return respond()

    http = anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handle))
    client = anthropic.Anthropic(api_key="not-a-key", http_client=http, max_retries=retries)
    return Claude("claude-haiku-5-5", "low", client=client), requests


def message(stop_reason="end_turn", text='{"answer": "yes"}'):
    content = [{"type": "thinking", "thinking": "", "signature": "x"}]
    if text:
        content.append({"type": "text", "text": text})
    return httpx2.Response(
        200,
        json={
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-haiku-5-5",
            "content": content,
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": {"input_tokens": 20_000, "output_tokens": 1_000},
        },
    )


def test_a_reply_and_its_cost():
    model, requests = claude(message)
    reply = model.reply("Be brief.", "Why?", SCHEMA)
    assert reply.data == {"answer": "yes"}
    # 20,000 tokens at $0.10 per million, and 1,000 at $0.50 per million
    assert reply.cost_usd == pytest.approx(0.002 + 0.0005)
    [sent] = requests
    assert (sent["model"], sent["system"]) == ("claude-haiku-5-5", "Be brief.")
    assert sent["output_config"]["format"] == {"type": "json_schema", "schema": SCHEMA}
    assert model.name == "claude-haiku-5-5, effort low"


@pytest.mark.parametrize("reason", ["refusal", "max_tokens", "schema_enforcement_failed"])
def test_an_unfinished_reply_is_an_error(reason):
    model, _ = claude(lambda: message(reason, text=None))
    with pytest.raises(LanguageModelError, match=reason):
        model.reply("", "Why?", SCHEMA)


def test_failures_have_one_type():
    def no_network():
        raise httpx2.ConnectError("no route")

    error = {"type": "error", "error": {"type": "rate_limit_error", "message": "slow down"}}
    for respond, expected in [
        (lambda: httpx2.Response(429, json=error), "HTTP 429"),
        (no_network, "no connection"),
    ]:
        model, _ = claude(respond)
        with pytest.raises(LanguageModelError, match=expected):
            model.reply("", "Why?", SCHEMA)


def test_waiting_for_the_rate_limit_is_not_counted_as_time_of_the_model():
    limited = httpx2.Response(429, headers={"retry-after-ms": "300"}, json={})
    responses = [limited, message()]
    model, requests = claude(lambda: responses.pop(0), retries=1)
    start = time.perf_counter()
    reply = model.reply("", "Why?", SCHEMA)
    assert len(requests) == 2 and time.perf_counter() - start >= 0.3
    assert 0 < reply.seconds < 0.3


def test_the_default_model_has_a_price():
    assert ANSWER_MODEL in PRICES
