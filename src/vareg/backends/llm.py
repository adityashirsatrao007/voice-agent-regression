"""OpenAI-compatible chat.completions backend with function calling.

Run against a local Qwen2.5 3B through llama.cpp; the reports are in
``docs/live-run/``. No hosted API has been called. The guards exist so that
running it without a key gives one actionable line rather than a traceback:

    BackendError: LLM_API_KEY (or SARVAM_API_KEY) is not set. Copy .env.example
    to .env and fill it in, or run --backend mock for an offline run.

Endpoint shape (POST ``{base}/chat/completions``, ``tools`` array,
``choices[0].message.tool_calls[].function.arguments`` as a JSON string) follows
the OpenAI surface every compatible provider reimplements. It is marked
``[verify]`` in the constants below — check it against the provider's current
docs before trusting a run.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Sequence

from ..prompts import PromptSpec
from ..registry import Tool, ToolContext, ToolRegistry
from .base import Backend, BackendError, Decision, ToolCall

# [verify] against the provider's current API docs.
DEFAULT_BASE_URL = "https://api.sarvam.ai/v1"


def _load_dotenv(path: Path) -> None:
    """Fill *unset* ``os.environ`` entries from a local ``KEY=VALUE`` file.

    stdlib only, because a zero-dependency core is a stated requirement; an
    explicit ``export`` still wins because populated keys are never overwritten.
    """
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        if key and key not in os.environ:
            os.environ[key] = value.strip().strip("'\"")


def _number_from_env(name: str, default: float | None) -> float | None:
    """Read a non-negative number; name the variable when it is not one."""
    raw = (os.environ.get(name) or "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        value = -1.0
    if not 0 <= value < float("inf"):
        raise BackendError(f"{name} must be a non-negative number, not {raw!r}")
    return value


def _api_message(message: dict[str, Any]) -> dict[str, Any]:
    """Convert an internal message to the chat.completions wire shape."""
    out: dict[str, Any] = {"role": message["role"], "content": message.get("content") or ""}
    if message["role"] == "tool":
        out["tool_call_id"] = message.get("tool_call_id", "")
    if message["role"] == "assistant" and message.get("tool_calls"):
        out["tool_calls"] = [
            {
                "id": call["id"],
                "type": "function",
                "function": {"name": call["name"], "arguments": json.dumps(call["args"])},
            }
            for call in message["tool_calls"]
        ]
    return out


class LLMBackend(Backend):
    name = "llm"

    def __init__(
        self,
        spec: PromptSpec,
        registry: ToolRegistry,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        timeout: float | None = None,
        temperature: float | None = None,
    ) -> None:
        super().__init__(spec, registry)
        _load_dotenv(Path(".env"))
        self.api_key = (
            api_key or os.environ.get("LLM_API_KEY") or os.environ.get("SARVAM_API_KEY") or ""
        ).strip()
        if not self.api_key:
            raise BackendError(
                "LLM_API_KEY (or SARVAM_API_KEY) is not set. Copy .env.example to .env "
                "and fill it in, or run --backend mock for an offline run."
            )
        # Validate the spec before touching the optional dependency: a
        # misconfigured backend must fail with the same message on every
        # machine, whether or not `requests` is installed. GitHub CI caught
        # this - on a requests-less runner the package error fired first and
        # the guard naming LLM_MODEL never ran.
        self.base_url = (base_url or os.environ.get("LLM_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
        self.model = (model or os.environ.get("LLM_MODEL") or "").strip()
        if not self.model:
            raise BackendError("LLM_MODEL is not set. Copy .env.example to .env and set it.")
        # A local model on a CPU can need minutes for the first, uncached prompt.
        self.timeout = timeout if timeout is not None else _number_from_env("LLM_TIMEOUT", 60.0)
        # None leaves the provider's default in place. Set 0 for repeatable runs.
        self.temperature = (
            temperature if temperature is not None else _number_from_env("LLM_TEMPERATURE", None)
        )
        self.usage = {"input_tokens": 0, "output_tokens": 0}
        self._http = None  # imported on first use; only this backend needs it

    def _library(self):
        """Import ``requests`` lazily so *building* a backend never requires it."""
        if self._http is None:
            try:
                import requests  # optional dependency: only this backend needs it
            except ImportError as exc:
                raise BackendError(
                    "the 'requests' package is required for --backend llm: pip install requests"
                ) from exc
            self._http = requests
        return self._http

    def _with_date(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Tell the model what day it is, as any deployed agent would.

        Callers say "12 October" with no year, so a model that is not told the
        date can only guess it. The prompt version's own date is used instead of
        the clock, which keeps runs comparable.
        """
        if messages and messages[0]["role"] == "system" and self.spec.date:
            first = messages[0]
            text = f"{first['content']}\n\nToday's date is {self.spec.date}."
            messages = [{**first, "content": text}, *messages[1:]]
        return messages

    def decide(self, messages: list[dict[str, Any]], tools: Sequence[Tool], ctx: ToolContext) -> Decision:
        http = self._library()
        payload = {
            "model": self.model,
            "messages": self._with_date([_api_message(m) for m in messages]),
            "tools": self.registry.json_schema(tools),
            "tool_choice": "auto",
        }
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        try:
            response = http.post(
                f"{self.base_url}/chat/completions",
                json=payload,
                headers={"Authorization": f"Bearer {self.api_key}"},
                timeout=self.timeout,
            )
        except http.RequestException as exc:  # pragma: no cover - network
            raise BackendError(f"chat.completions request failed: {exc}") from exc
        if response.status_code != 200:
            raise BackendError(
                f"chat.completions returned HTTP {response.status_code}: {response.text[:300]}"
            )
        try:
            data = response.json()
            choice = data["choices"][0]["message"]
        except (ValueError, KeyError, IndexError) as exc:
            raise BackendError(f"unexpected chat.completions response: {exc}") from exc

        usage = data.get("usage") or {}
        if self.usage is not None:
            self.usage["input_tokens"] += int(usage.get("prompt_tokens") or 0)
            self.usage["output_tokens"] += int(usage.get("completion_tokens") or 0)

        calls: list[ToolCall] = []
        for index, raw in enumerate(choice.get("tool_calls") or [], start=1):
            function = raw.get("function") or {}
            arguments = function.get("arguments") or "{}"
            try:
                args = json.loads(arguments) if isinstance(arguments, str) else dict(arguments)
            except json.JSONDecodeError:
                # A model emitting non-JSON arguments must fail visibly at the
                # validator, not silently become an empty call.
                args = {"_malformed_arguments": str(arguments)}
            if not isinstance(args, dict):
                args = {"_malformed_arguments": str(arguments)}
            calls.append(
                ToolCall(
                    name=str(function.get("name") or ""),
                    args=args,
                    id=str(raw.get("id") or f"call_{index}"),
                )
            )
        return Decision(content=str(choice.get("content") or ""), tool_calls=tuple(calls))
