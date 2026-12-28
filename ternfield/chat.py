"""Minimal client for OpenAI-compatible chat completions with tool calling.

Standard library only. urllib honours HTTPS_PROXY / HTTP_PROXY / NO_PROXY.

Every HTTP attempt is logged in `stats["attempts"]` as
`{"request", "start_s", "status", "seconds", "returned"}`: the number of the
completion it belongs to, when it was sent, the HTTP status or the name of the
exception that ended it, how long it took, and whether it gave a usable reply.
"""

import http.client
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass

ENDPOINT = "/chat/completions"
LOCAL_HOSTS = ("localhost", "127.0.0.1", "::1")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect would carry the API key to another address, so it is an error instead."""

    def redirect_request(self, *args, **kwargs):
        return None


_opener = urllib.request.build_opener(_NoRedirect)


class InfraError(Exception):
    """The API could not give an answer; this says nothing about the model's policy."""


def endpoint_url(base_url: str) -> str:
    base_url = base_url.rstrip("/")
    return base_url if base_url.endswith(ENDPOINT) else base_url + ENDPOINT


def new_stats() -> dict:
    """Counters that `ChatClient.complete` adds to; reasoning tokens and cost stay None until the API reports them."""
    return {
        "model": None,
        "api_requests": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "reasoning_tokens": None,
        "cost_usd": None,
        "retry_wait_s": 0.0,
        "attempts": [],
    }


def _failure_name(error: Exception) -> str:
    """The class of what went wrong; urllib wraps a failed connection, so the wrapped error is named."""
    reason = getattr(error, "reason", None)
    return type(reason if isinstance(reason, Exception) else error).__name__


def _count_usage(stats: dict, usage: dict) -> None:
    stats["prompt_tokens"] += usage.get("prompt_tokens") or 0
    stats["completion_tokens"] += usage.get("completion_tokens") or 0
    reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
    if reasoning is not None:
        stats["reasoning_tokens"] = (stats["reasoning_tokens"] or 0) + reasoning
    if "cached_prompt_tokens" in stats:  # counted only for a caller that asks for it by having the key
        stats["cached_prompt_tokens"] += (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    if usage.get("cost") is not None:
        stats["cost_usd"] = (stats["cost_usd"] or 0.0) + usage["cost"]


def _output_tokens(usage: dict) -> int | None:
    """The output tokens of one reply as the API counted them; None when it gave no count."""
    count = usage.get("completion_tokens")
    return count if type(count) is int and count >= 0 else None


@dataclass(frozen=True)
class ChatClient:
    base_url: str
    model: str
    api_key: str
    auth_header: str = "Authorization"
    auth_prefix: str = "Bearer "
    temperature: float | None = None  # None: not sent, the server's default applies
    max_output_tokens: int | None = None  # None: not sent
    request_timeout: float = 120.0
    max_tries: int = 6
    backoff_s: float = 1.0  # wait before the first retry; doubles for every further one
    extra_body: dict | None = None  # merged into the request payload last, so it can override the fields above

    def __post_init__(self):
        url = urllib.parse.urlsplit(self.base_url)
        if url.scheme != "https" and not (url.scheme == "http" and url.hostname in LOCAL_HOSTS):
            raise ValueError(f"base URL must use https (plain http only for a local server): {self.base_url}")

    def complete(
        self, messages: list[dict], tools: list[dict], stats: dict, epoch: float | None = None
    ) -> tuple[dict, float]:
        """One completion, retried on 429, 5xx, timeouts and broken connections.

        Returns the assistant message and the latency of the HTTP attempt that
        succeeded: wall-clock seconds from sending the request to having the
        parsed body. Failed attempts and the waits between attempts are not
        part of it; their time is added to `stats["retry_wait_s"]`. Also adds
        every HTTP request and the reported token usage and cost to `stats`,
        stores the model name the server reports, and logs every attempt.
        When `stats` has a list `reply_output_tokens`, the output token count of
        the reply is appended to it, None when the API gave none.
        `epoch` is the `time.perf_counter()` value the attempts' `start_s` count
        from; without it they count from this call.
        """
        payload = {"model": self.model, "messages": messages}
        if tools:
            payload["tools"] = tools
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        if self.max_output_tokens is not None:
            payload["max_tokens"] = self.max_output_tokens
        if self.extra_body:
            payload.update(self.extra_body)
        request = urllib.request.Request(
            endpoint_url(self.base_url),
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json", self.auth_header: self.auth_prefix + self.api_key},
        )
        called = time.perf_counter()
        epoch = called if epoch is None else epoch
        number = stats["attempts"][-1]["request"] + 1 if stats["attempts"] else 0

        def log(sent: float, status: int | str, returned: bool) -> float:
            seconds = time.perf_counter() - sent
            entry = {"request": number, "start_s": round(sent - epoch, 3), "status": status}
            stats["attempts"].append({**entry, "seconds": round(seconds, 3), "returned": returned})
            return seconds

        for attempt in range(self.max_tries):
            if attempt:
                time.sleep(self.backoff_s * 2 ** (attempt - 1))
            stats["api_requests"] += 1
            sent = time.perf_counter()
            try:
                with _opener.open(request, timeout=self.request_timeout) as response:
                    body = json.loads(response.read())
                message = body["choices"][0]["message"]
            except urllib.error.HTTPError as error:
                problem = f"HTTP {error.code}: {error.read().decode(errors='replace')[:500]}"
                log(sent, error.code, False)
                if error.code != 429 and error.code < 500:
                    raise InfraError(problem) from error
            except (OSError, http.client.HTTPException, ValueError, LookupError, TypeError) as error:
                log(sent, _failure_name(error), False)
                problem = f"{type(error).__name__}: {error}"
            else:
                latency = log(sent, 200, True)
                stats["retry_wait_s"] += sent - called
                usage = body.get("usage") or {}
                _count_usage(stats, usage)
                if "reply_output_tokens" in stats:
                    stats["reply_output_tokens"].append(_output_tokens(usage))
                stats["model"] = body.get("model", stats["model"])
                return message, latency
        raise InfraError(f"gave up after {self.max_tries} tries; last problem: {problem}")
