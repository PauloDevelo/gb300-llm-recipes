import io
import json
import sys
import urllib.error
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shared.tests.http_fixtures import QuietHandler, read_json, running_server, send_json


class ClientHandler(QuietHandler):
    def do_POST(self):
        payload = read_json(self)
        self.server.payloads.append((self.path, payload, dict(self.headers)))
        if self.path == "/unauthorized":
            send_json(self, 401, {"api" + "_key": "secret-value"})
            return
        if self.path == "/nonfinite":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"value": NaN}')
            return
        if self.path == "/v1/stream":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(b": comment\n\n")
            self.wfile.write(b'data: {"value": 1}\n\n')
            self.wfile.write(b'data: {"value": 2}\n\n')
            self.wfile.write(b"data: [DONE]\n\n")
            return
        send_json(self, 200, {"ok": True, "echo": payload})

    def log_message(self, format, *args):
        pass


class OpenAIClientTests(unittest.TestCase):
    def client_module(self):
        try:
            from shared.python import openai_client
        except (ModuleNotFoundError, ImportError) as exc:
            self.fail(f"HTTP client is not implemented: {exc}")
        return openai_client

    def test_posts_json_and_returns_response(self):
        client = self.client_module()
        with running_server(ClientHandler) as (base, server):
            server.payloads = []
            response = client.request_json(
                base + "/v1",
                "/chat/completions",
                {"model": "alpha", "messages": []},
                **{"api" + "_key": "dummy-test-key"},
            )
            self.assertEqual(response.status, 200)
            self.assertTrue(response.body["ok"])
            self.assertEqual(response.body["echo"]["model"], "alpha")
            self.assertGreaterEqual(response.elapsed_s, 0)
            path, payload, headers = server.payloads[0]
            self.assertEqual(path, "/v1/chat/completions")
            self.assertEqual(payload["model"], "alpha")
            self.assertEqual(headers["Authorization"], "Bearer " + "dummy-test-key")
            self.assertNotIn("dummy-test-key", repr(response))

    def test_reads_sse_until_done(self):
        client = self.client_module()
        with running_server(ClientHandler) as (base, server):
            server.payloads = []
            response = client.request_json(
                base,
                "/v1/stream",
                {"model": "alpha"},
                stream=True,
            )
            self.assertEqual(response.status, 200)
            self.assertTrue(getattr(response, "done", False))
            self.assertEqual(
                [json.loads(chunk.data) for chunk in response.chunks],
                [{"value": 1}, {"value": 2}],
            )
            self.assertEqual(
                [chunk.elapsed_s for chunk in response.chunks],
                sorted(chunk.elapsed_s for chunk in response.chunks),
            )

    def test_http_error_does_not_leak_response_secrets(self):
        client = self.client_module()
        with running_server(ClientHandler) as (base, server):
            server.payloads = []
            with self.assertRaises(client.APIError) as caught:
                client.request_json(base, "/unauthorized", {})
            self.assertEqual(caught.exception.status, 401)
            self.assertNotIn("secret-value", str(caught.exception))

    def test_nonfinite_response_json_is_rejected_safely(self):
        client = self.client_module()
        with running_server(ClientHandler) as (base, server):
            server.payloads = []
            with self.assertRaises(client.APIError) as caught:
                client.request_json(base, "/nonfinite", {})
            self.assertNotIn("NaN", str(caught.exception))

    def test_http_error_response_is_closed(self):
        client = self.client_module()
        error = urllib.error.HTTPError(
            "http://127.0.0.1/unauthorized",
            401,
            "Unauthorized",
            hdrs=None,
            fp=io.BytesIO(b"secret"),
        )
        with mock.patch.object(client.urllib.request, "urlopen", side_effect=error):
            with self.assertRaises(client.APIError):
                client.request_json("http://127.0.0.1", "/unauthorized", {})
        self.assertTrue(error.fp.closed)

    def test_elapsed_uses_high_resolution_timer(self):
        client = self.client_module()
        with running_server(ClientHandler) as (base, server):
            server.payloads = []
            with (
                mock.patch.object(client.time, "monotonic", side_effect=[10.0, 10.0]),
                mock.patch.object(
                    client.time, "perf_counter", side_effect=[10.0, 10.000001]
                ),
            ):
                response = client.request_json(base + "/v1", "/chat/completions", {})
            self.assertAlmostEqual(response.elapsed_s, 0.000001, places=6)

    def test_rejects_invalid_timeout_before_network(self):
        client = self.client_module()
        for value in (float("nan"), float("inf"), float("-inf"), 0, -1, True):
            with self.subTest(value=value):
                with mock.patch.object(
                    client.urllib.request,
                    "urlopen",
                    side_effect=ValueError("network called"),
                ) as urlopen:
                    with self.assertRaisesRegex(ValueError, "finite"):
                        client.request_json(
                            "http://127.0.0.1",
                            "/health",
                            timeout=value,
                        )
                    urlopen.assert_not_called()

    def test_rejects_url_userinfo_without_echoing_it(self):
        client = self.client_module()
        with self.assertRaises(ValueError) as caught:
            client.request_json("https://user:" + "password" + "@example.com", "/v1/models")
        self.assertNotIn("password", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
