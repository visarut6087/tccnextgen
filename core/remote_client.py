import json
import os
import threading
import time
from dataclasses import dataclass, field
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .api_adapters import resolve_endpoint
from .storage import json_text


class RemoteError(Exception):
    def __init__(self, message, retryable=False, fatal=False, http_status=None):
        super().__init__(message)
        self.retryable = retryable
        self.fatal = fatal
        self.http_status = http_status

    @property
    def stops_batch(self):
        return self.fatal or self.http_status in (400, 404, 422)


class BudgetExceeded(RemoteError):
    def __init__(self, message):
        super().__init__(message, fatal=True)


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


@dataclass
class Usage:
    total_api_calls: int = 0
    retry_count: int = 0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    usage_reported_calls: int = 0
    reported_models: list[str] = field(default_factory=list)

    def record(self, value):
        reported = {}
        for key in ("prompt_tokens", "completion_tokens"):
            count = value.get(key) if isinstance(value, dict) else None
            if type(count) is int and count >= 0:
                setattr(self, key, (getattr(self, key) or 0) + count)
                reported[key] = count
        if len(reported) == 2:
            self.usage_reported_calls += 1
            return sum(reported.values())
        return None


class Budget:
    def __init__(self, requests=None, tokens=None):
        self.requests_remaining = requests
        self.tokens_remaining = tokens
        self.lock = threading.Lock()

    def reserve(self, estimate):
        with self.lock:
            if self.requests_remaining is not None and self.requests_remaining < 1:
                raise BudgetExceeded("API request budget exhausted")
            if self.tokens_remaining is not None and self.tokens_remaining < estimate:
                raise BudgetExceeded("API token budget cannot reserve the next call")
            if self.requests_remaining is not None:
                self.requests_remaining -= 1
            if self.tokens_remaining is not None:
                self.tokens_remaining -= estimate

    def reconcile(self, estimate, actual):
        with self.lock:
            if self.tokens_remaining is not None and actual is not None:
                self.tokens_remaining += estimate - actual


DEFAULT_URL = "http://localhost:11434/api/chat"


class RemoteClient:
    def __init__(self, url, model, key="", timeout=120, retries=3, concurrency=1,
                 budget=None, transport=None, sleep=time.sleep):
        self.adapter, self.models_url = resolve_endpoint(url)
        if not model.strip():
            raise ValueError("Set OLLAMA_MODEL to the model ID served at OLLAMA_URL.")
        if timeout <= 0 or not 0 <= retries <= 10 or not 1 <= concurrency <= 8:
            raise ValueError("Set a model, positive timeout, 0–10 retries and concurrency between 1 and 8.")
        if key and (any(not 33 <= ord(c) <= 126 for c in key) or key in model):
            raise ValueError("Invalid OLLAMA_API_KEY or OLLAMA_MODEL.")
        self.url = url
        self.protocol = self.adapter.name
        self.model = model
        self.key = key
        self.timeout = timeout
        self.retries = retries
        self.concurrency = concurrency
        self.budget = budget or Budget()
        self.transport = transport or self._http
        self.sleep = sleep
        self.cancel = threading.Event()

    @classmethod
    def from_env(cls, requests=None, tokens=None):
        env = os.environ.get
        try:
            timeout = int(env("API_TIMEOUT", "120"))
            retries = int(env("API_MAX_RETRIES", "3"))
            concurrency = int(env("API_CONCURRENCY", "1"))
        except ValueError:
            raise ValueError("API_TIMEOUT, API_MAX_RETRIES and API_CONCURRENCY must be integers.") from None
        return cls(env("OLLAMA_URL", DEFAULT_URL), env("OLLAMA_MODEL", ""), env("OLLAMA_API_KEY", ""),
                   timeout, retries, concurrency,
                   Budget(requests, tokens))

    def _http(self, url, payload):
        body = None if payload is None else json_text(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = f"Bearer {self.key}"
        try:
            req = Request(url, data=body, headers=headers)
            with build_opener(NoRedirect()).open(req, timeout=self.timeout) as response:
                raw = response.read()
        except HTTPError as exc:
            status = exc.code
            exc.close()
            can_retry = status in (408, 429) or status >= 500
            raise RemoteError(f"HTTP {status}", can_retry, can_retry or status in (401, 403),
                              status) from None
        except (URLError, TimeoutError, OSError):
            raise RemoteError("API connection or timeout", retryable=True, fatal=True) from None
        except (ValueError, UnicodeError):
            raise RemoteError("API request could not be encoded", fatal=True) from None
        try:
            return json.loads(raw)
        except (ValueError, UnicodeError):
            raise RemoteError("Invalid API response JSON", retryable=True) from None

    def models(self):
        self.budget.reserve(0)
        data = self.transport(self.models_url, None)
        try:
            ids = self.adapter.models(data)
            if not all(isinstance(item, str) for item in ids):
                raise ValueError
            return ids
        except (KeyError, TypeError, ValueError, AttributeError):
            raise RemoteError("Invalid model listing") from None

    def chat(self, prompt, item, generation, validate, usage):
        messages = [{"role": "system", "content": prompt}, {"role": "user", "content": json_text(item)}]
        payload = self.adapter.payload(self.model, messages, generation)
        estimate = len(json_text(messages).encode("utf-8")) + generation["max_tokens"] + 128
        for attempt in range(self.retries + 1):
            if self.cancel.is_set():
                raise BudgetExceeded("Run cancelled")
            self.budget.reserve(estimate)
            usage.total_api_calls += 1
            usage.retry_count += int(attempt > 0)
            try:
                result = self.transport(self.url, payload)
                metadata = result if isinstance(result, dict) else {}
                model = metadata.get("model")
                if (isinstance(model, str) and model and model not in usage.reported_models
                        and not (self.key and self.key in model)):
                    usage.reported_models.append(model)
                actual = usage.record(self.adapter.usage(metadata))
                self.budget.reconcile(estimate, actual)
                try:
                    content = self.adapter.content(result)
                    row = json.loads(content, parse_constant=reject_constant)
                    if not isinstance(row, dict):
                        raise ValueError
                    if self.key and (self.key in content or contains_text(row, self.key)):
                        raise RemoteError("API response contained credential material", fatal=True)
                    return validate(row)
                except (ValueError, TypeError, KeyError, IndexError, AttributeError):
                    raise RemoteError("Invalid JSON or unexpected response schema", retryable=True) from None
            except RemoteError as exc:
                if not exc.retryable or attempt == self.retries:
                    raise
                delay = min(2 ** attempt, 16)
                if self.sleep is time.sleep:
                    self.cancel.wait(delay)
                else:
                    self.sleep(delay)


def reject_constant(value):
    raise ValueError(value)


def contains_text(value, needle):
    if isinstance(value, dict):
        return any(needle in key or contains_text(item, needle) for key, item in value.items())
    if isinstance(value, list):
        return any(contains_text(item, needle) for item in value)
    return isinstance(value, str) and needle in value


def probe_api(client, generation):
    result = {"model": client.model, "protocol": client.protocol, "listing": None,
              "chat": None, "structured_json": None,
              "temperature": "omitted" if generation.get("temperature") is None else "unverified",
              "seed": "omitted" if generation.get("seed") is None else "unverified"}
    try:
        result["listing"] = "available" if client.model in client.models() else "model_not_listed"
    except RemoteError as exc:
        result["listing"] = "unsupported" if exc.http_status in (404, 405, 501) else str(exc)
        if exc.fatal and result["listing"] != "unsupported":
            return result
    def valid(row):
        if row.get("ok") is not True:
            raise ValueError
        return row
    usage = Usage()
    plain = {**generation, "temperature": None, "seed": None, "structured": False}
    prompt = 'Return exactly {"ok":true} as JSON.'
    for key in ("chat", "temperature", "seed", "structured_json"):
        options = plain.copy()
        if key in ("temperature", "seed"):
            if generation.get(key) is None:
                continue
            options[key] = generation[key]
        if key == "structured_json":
            options["structured"] = True
        try:
            client.chat(prompt, {}, options, valid, usage)
        except RemoteError as exc:
            result[key] = ("unsupported_or_rejected" if key != "chat" and exc.http_status in (400, 422)
                           else str(exc))
            if key == "chat" or exc.fatal:
                break
        else:
            result[key] = "accepted" if key in ("temperature", "seed") else "ok"
    result["usage"] = vars(usage)
    return result
