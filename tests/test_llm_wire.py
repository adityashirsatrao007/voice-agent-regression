"""The ``chat.completions`` wire contract, tested without a socket or `requests`.

``LLMBackend`` imports `requests` lazily and caches it in ``_http``, so these
tests inject a recording stand-in. That pins the exact payload we send, the
response shapes we accept, token accounting and the error text an endpoint
failure produces — the parts a live model cannot make deterministic.
"""

from __future__ import annotations

import json
import os
import unittest
from unittest import mock

from vareg.backends.base import BackendError
from vareg.backends.llm import LLMBackend, _api_message
from vareg.prompts import load_spec
from vareg.registry import DEFAULT_REGISTRY, ToolContext

CLEAN_ENV = {"LLM_API_KEY": "", "SARVAM_API_KEY": "", "LLM_MODEL": "", "LLM_BASE_URL": "",
             "LLM_TIMEOUT": "", "LLM_TEMPERATURE": ""}
BASE_URL = "https://llm.example.test/v1"


class FakeResponse:
    def __init__(self, payload, status_code: int = 200) -> None:
        self._payload = payload
        self.status_code = status_code
        self.text = (
            json.dumps(payload) if isinstance(payload, (dict, list)) else str(payload)
        )

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


class FakeHTTP:
    """Records the request and replays a canned response (or raises)."""

    class RequestException(Exception):
        pass

    def __init__(self, response=None, error: Exception | None = None) -> None:
        self.response = response
        self.error = error
        self.calls: list[dict] = []

    def post(self, url, **kwargs):
        self.calls.append({"url": url, **kwargs})
        if self.error is not None:
            raise self.error
        return self.response


def completion(content: str = "", tool_calls=None, usage=None) -> dict:
    message = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    return {"choices": [{"message": message}], "usage": usage or {}}


def call(name: str, arguments, call_id: str = "call_1") -> dict:
    return {
        "id": call_id,
        "type": "function",
        "function": {
            "name": name,
            "arguments": arguments if isinstance(arguments, str) else json.dumps(arguments),
        },
    }


class WireTests(unittest.TestCase):
    def setUp(self) -> None:
        patcher = mock.patch.dict(
            os.environ,
            {**CLEAN_ENV, "LLM_API_KEY": "test-key", "LLM_MODEL": "test-model"},
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        loader = mock.patch("vareg.backends.llm._load_dotenv")
        loader.start()
        self.addCleanup(loader.stop)

    def backend(self, response=None, error=None) -> tuple[LLMBackend, FakeHTTP]:
        backend = LLMBackend(load_spec(), DEFAULT_REGISTRY, base_url=BASE_URL)
        http = FakeHTTP(response or FakeResponse(completion("hello")), error=error)
        backend._http = http
        return backend, http

    def decide(self, backend: LLMBackend, messages=None, tools=None):
        tools = tools if tools is not None else DEFAULT_REGISTRY.allowed(("verify_identity",))
        return backend.decide(
            messages or [{"role": "user", "content": "mera naam kya hai"}],
            tools,
            ToolContext(),
        )

    # -- request ---------------------------------------------------------
    def test_target_url_and_bearer_token(self) -> None:
        backend, http = self.backend()
        self.decide(backend)
        self.assertEqual(http.calls[0]["url"], f"{BASE_URL}/chat/completions")
        self.assertEqual(
            http.calls[0]["headers"], {"Authorization": "Bearer test-key"}
        )

    def test_payload_carries_model_messages_and_tool_schema(self) -> None:
        backend, http = self.backend()
        self.decide(backend)
        payload = http.calls[0]["json"]
        self.assertEqual(payload["model"], "test-model")
        self.assertEqual(payload["tool_choice"], "auto")
        self.assertEqual(
            payload["messages"],
            [{"role": "user", "content": "mera naam kya hai"}],
        )
        self.assertEqual([tool["function"]["name"] for tool in payload["tools"]],
                         ["verify_identity"])

    def test_temperature_and_timeout_come_from_the_environment(self) -> None:
        backend, http = self.backend()
        self.decide(backend)
        self.assertNotIn("temperature", http.calls[0]["json"])
        self.assertEqual(http.calls[0]["timeout"], 60.0)

        with mock.patch.dict(os.environ, {"LLM_TEMPERATURE": "0", "LLM_TIMEOUT": "300"}):
            backend, http = self.backend()
        self.decide(backend)
        self.assertEqual(http.calls[0]["json"]["temperature"], 0.0)
        self.assertEqual(http.calls[0]["timeout"], 300.0)

        for bad in ("warm", "-1", "nan"):
            with (
                self.subTest(bad=bad),
                mock.patch.dict(os.environ, {"LLM_TEMPERATURE": bad}),
                self.assertRaisesRegex(BackendError, "LLM_TEMPERATURE"),
            ):
                self.backend()

    def test_system_message_states_the_prompt_date(self) -> None:
        backend, http = self.backend()
        messages = [
            {"role": "system", "content": "You are Sarva."},
            {"role": "user", "content": "12 October please"},
        ]
        self.decide(backend, messages=messages)
        sent = http.calls[0]["json"]["messages"]
        self.assertEqual(
            sent[0]["content"],
            f"You are Sarva.\n\nToday's date is {backend.spec.date}.",
        )
        # The conversation the harness scores is left as it was.
        self.assertEqual(messages[0]["content"], "You are Sarva.")

    def test_tool_schema_sends_real_regular_expressions(self) -> None:
        backend, http = self.backend()
        self.decide(backend)
        phone = http.calls[0]["json"]["tools"][0]["function"]["parameters"]["properties"]["phone"]
        self.assertRegex("9876543210", phone["pattern"])
        self.assertNotRegex("12345", phone["pattern"])

    def test_assistant_tool_calls_round_trip_as_json_arguments(self) -> None:
        message = _api_message(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "call_9", "name": "verify_identity", "args": {"phone": "9876543210"}}
                ],
            }
        )
        self.assertEqual(message["tool_calls"][0]["function"]["name"], "verify_identity")
        self.assertEqual(
            json.loads(message["tool_calls"][0]["function"]["arguments"]),
            {"phone": "9876543210"},
        )

    def test_tool_results_keep_the_call_id(self) -> None:
        message = _api_message(
            {"role": "tool", "content": '{"ok": true}', "tool_call_id": "call_9"}
        )
        self.assertEqual(message["tool_call_id"], "call_9")

    # -- response --------------------------------------------------------
    def test_tool_calls_are_parsed_in_order(self) -> None:
        backend, _ = self.backend(
            FakeResponse(
                completion(
                    tool_calls=[
                        call("verify_identity", {"phone": "9876543210"}, "call_a"),
                        call("lookup_account", {"account_id": "ACC-1234"}, "call_b"),
                    ]
                )
            )
        )
        decision = self.decide(backend)
        self.assertEqual([c.name for c in decision.tool_calls],
                         ["verify_identity", "lookup_account"])
        self.assertEqual(decision.tool_calls[0].args, {"phone": "9876543210"})
        self.assertEqual(decision.tool_calls[1].id, "call_b")
        self.assertEqual(decision.content, "")

    def test_missing_call_id_gets_a_stable_fallback(self) -> None:
        backend, _ = self.backend(
            FakeResponse(
                completion(tool_calls=[{"function": {"name": "verify_identity",
                                                     "arguments": '{"phone": "9876543210"}'}}])
            )
        )
        decision = self.decide(backend)
        self.assertEqual(decision.tool_calls[0].id, "call_1")

    def test_malformed_arguments_are_kept_for_the_validator(self) -> None:
        backend, _ = self.backend(
            FakeResponse(completion(tool_calls=[call("verify_identity", "not json")]))
        )
        decision = self.decide(backend)
        self.assertEqual(
            decision.tool_calls[0].args, {"_malformed_arguments": "not json"}
        )

    def test_non_object_arguments_are_rejected_the_same_way(self) -> None:
        backend, _ = self.backend(
            FakeResponse(completion(tool_calls=[call("verify_identity", ["9876543210"])]))
        )
        decision = self.decide(backend)
        self.assertIn("_malformed_arguments", decision.tool_calls[0].args)

    def test_usage_accumulates_across_turns(self) -> None:
        backend, _ = self.backend(
            FakeResponse(completion("ok", usage={"prompt_tokens": 11, "completion_tokens": 4}))
        )
        self.decide(backend)
        self.decide(backend)
        self.assertEqual(backend.usage, {"input_tokens": 22, "output_tokens": 8})

    # -- failures --------------------------------------------------------
    def test_http_error_reports_status_and_body(self) -> None:
        backend, _ = self.backend(FakeResponse("rate limited", status_code=429))
        with self.assertRaises(BackendError) as caught:
            self.decide(backend)
        self.assertIn("HTTP 429", str(caught.exception))
        self.assertIn("rate limited", str(caught.exception))

    def test_request_exception_is_wrapped(self) -> None:
        backend, _ = self.backend(error=FakeHTTP.RequestException("connection refused"))
        with self.assertRaises(BackendError) as caught:
            self.decide(backend)
        self.assertIn("chat.completions request failed", str(caught.exception))
        self.assertIn("connection refused", str(caught.exception))

    def test_unparseable_body_is_reported_not_swallowed(self) -> None:
        backend, _ = self.backend(FakeResponse(ValueError("no json")))
        with self.assertRaisesRegex(BackendError, "unexpected chat.completions response"):
            self.decide(backend)

    def test_missing_choices_is_reported(self) -> None:
        backend, _ = self.backend(FakeResponse({"usage": {}}))
        with self.assertRaisesRegex(BackendError, "unexpected chat.completions response"):
            self.decide(backend)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
