"""Exercise start.sh with a real Affordance runtime and local VM, SASH and chat mocks."""

import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from smoke_test import (
    AFFORDANCE_BIN, AFFORDANCE_HOME, FAKE_JPEG_DATA_URL, HERE, LUMINE2_TOK, MockState,
    http_json, pick_free_port, start_vm_server, wait_for,
)

OBJECTIVE = "Locate the target."
DIRECTIVE = "Move the pointer toward the blue square."


class PlannerTest(unittest.TestCase):
    def test_preflight(self):
        with tempfile.TemporaryDirectory() as tmp:
            tokens = Path(tmp) / "ref" / "tokenizers"
            tokens.mkdir(parents=True)
            (tokens / "LumineResearch__Lumine2.json").touch()
            env = dict(
                PATH=os.environ["PATH"], AFFORDANCE_HOME=tmp, AFFORDANCE_BIN=str(AFFORDANCE_BIN),
                SKYDIVE_CONTROL_TOKEN="mock-desktop-key", RUN_DIR=tmp,
            )
            chat = {"PLANNER_BACKEND": "openai", "PLANNER_MODEL": "mock-vision"}
            cases = [
                ({}, "missing tokenizer"),  # The default still needs the DeepSeek tokenizer.
                ({"PLANNER_BACKEND": "unknown"}, "PLANNER_BACKEND"),
                (chat, "PLANNER_BASE_URL"),
                ({**chat, "PLANNER_BASE_URL": "http://localhost/v1/chat/completions"}, "PLANNER_BASE_URL"),
                ({**chat, "PLANNER_BASE_URL": "http://localhost/v1",
                  "PLANNER_API_KEY_FILE": str(Path(tmp) / "missing")}, "PLANNER_API_KEY_FILE"),
                ({"PLANNER_BACKEND": "openai", "PLANNER_BASE_URL": "http://localhost/v1"}, "PLANNER_MODEL"),
                ({**chat, "PLANNER_BASE_URL": "http://localhost/v1", "PLANNER_MAX_TOKENS": "64"}, "PLANNER_MAX_TOKENS"),
            ]
            for settings, message in cases:
                with self.subTest(settings=settings):
                    result = subprocess.run(
                        ["./start.sh"], cwd=HERE, env={**env, **settings},
                        capture_output=True, text=True, timeout=5,
                    )
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(message, result.stderr)

    def test_handoff_with_bearer(self):
        self.check_handoff(authenticated=True)

    def test_handoff_without_model_listing(self):
        self.check_handoff(authenticated=False)

    def test_max_tokens_override(self):
        self.check_handoff(authenticated=False, planner_max_tokens=2048)

    def check_handoff(self, authenticated, planner_max_tokens=None):
        state = MockState()
        state.expected_control_token = "mock-desktop-key"
        vm, vm_url = start_vm_server(state)
        self.addCleanup(vm.server_close)
        self.addCleanup(vm.shutdown)
        requests = []
        finish = threading.Event()

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def reply(self, data, content_type="application/json"):
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.end_headers()
                self.wfile.write(data.encode())

            def do_GET(self):
                if self.path == "/health":
                    self.reply("{}")
                elif self.path == "/planner/v1/models" and authenticated:
                    if self.headers.get("Authorization") == "Bearer some-test-key":
                        self.reply('{"data":[{"id":"mock-vision"}]}')
                    else:
                        self.send_error(401)
                else:
                    self.send_error(404)

            def do_POST(self):
                if self.path == "/reset":
                    return self.reply("{}")
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path == "/v1/chat/completions":
                    # Only the planner's hint can trigger this movement on the mock desktop.
                    parts = body["messages"][-1]["content"]
                    directed = any(DIRECTIVE in p.get("text", "") for p in parts)
                    dx = 12 if directed and not finish.is_set() else 0
                    action = f"<|action_start|>{dx} 0 0" + "<|action_sep|>" * 6 + "<|action_end|>"
                    return self.reply(json.dumps({"choices": [{"message": {"content": action}}]}))
                if self.path != "/planner/v1/chat/completions":
                    return self.send_error(404)
                requests.append((self.headers.get("Authorization"), body))
                mode = "DONE_QUIET" if finish.is_set() else "ACT"
                arguments = json.dumps({"mode": mode, "directive": DIRECTIVE})
                # Real streams split a single tool's JSON arguments across deltas.
                call = {
                    "index": 0, "id": f"call_{len(requests)}", "type": "function",
                    "function": {"name": "handoff", "arguments": arguments[:12]},
                }
                rest = {"index": 0, "function": {"arguments": arguments[12:]}}
                chunks = []
                for delta in ({"tool_calls": [call]}, {"tool_calls": [rest]}, {}):
                    choice = {"index": 0, "delta": delta, "finish_reason": None if delta else "tool_calls"}
                    chunks.append("data: " + json.dumps({"choices": [choice]}))
                chunks.append("data: [DONE]")
                self.reply("\n\n".join(chunks) + "\n\n", "text/event-stream")

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        url = f"http://127.0.0.1:{server.server_port}"
        listen = f"127.0.0.1:{pick_free_port()}"
        with tempfile.TemporaryDirectory() as tmp:
            # Give the launcher only the motor tokenizer, even on a full DeepSeek setup.
            home = Path(tmp)
            (home / "views").symlink_to(AFFORDANCE_HOME / "views", target_is_directory=True)
            tokens = home / "ref" / "tokenizers"
            tokens.mkdir(parents=True)
            (tokens / "LumineResearch__Lumine2.json").symlink_to(LUMINE2_TOK.resolve())
            # Use a private deployment to exercise existing local overrides without
            # reading or changing the developer's own affordance.local.yaml.
            app = home / "app"
            app.mkdir()
            for name in ("start.sh", "affordance.yaml", "affordance.sash.yaml", "affordance.openai.yaml",
                         "openskydive.tsx", "slow_brain.tsx", "motor.tsx", "motor.tss", "voice.tsx",
                         "voice_bridge.py", "voice_intent_stream.py"):
                (app / name).symlink_to(HERE / name)
            (app / "affordance.local.yaml").write_text(
                "models:\n  deepseek_v41:\n    key_env: MOCK_DEEPSEEK_TOKEN\n    ranks: 1\n"
            )
            key = home / "planner's #1.env"
            env = dict(
                os.environ, AFFORDANCE_HOME=tmp, AFFORDANCE_BIN=str(AFFORDANCE_BIN),
                PLANNER_BACKEND="openai", PLANNER_BASE_URL=f"{url}/planner/v1/", PLANNER_MODEL="mock-vision",
                PLANNER_API_KEY_FILE=str(key) if authenticated else "", MOCK_DEEPSEEK_TOKEN="old-key",
                SASH_URL=url, VM_AGENT_URL=vm_url, LISTEN=listen,
                LUMINE2_URL=url, DEEPSEEK_URL=url, RUN_DIR=tmp, VOICE_PYTHON=sys.executable,
                SKYDIVE_OBJECTIVE=OBJECTIVE, SKYDIVE_CONTROL_TOKEN=state.expected_control_token,
            )
            if planner_max_tokens is not None:
                env["PLANNER_MAX_TOKENS"] = str(planner_max_tokens)
            if authenticated:
                key.write_text("PLANNER_API_KEY=incorrect-key\n")
                denied = subprocess.run(["./start.sh"], cwd=app, env=env, capture_output=True, text=True, timeout=5)
                self.assertNotEqual(denied.returncode, 0)
                self.assertIn("HTTP 401", denied.stderr)
                self.assertNotIn("incorrect-key", denied.stdout + denied.stderr)
                self.assertFalse((home / "runtime.log").exists())
                key.write_text("PLANNER_API_KEY=some-test-key\n")
            proc = subprocess.Popen(["./start.sh"], cwd=app, env=env, start_new_session=True)
            try:
                def moved():
                    self.assertIsNone(proc.poll(), "start.sh exited early")
                    with state.lock:
                        return any(sum(s["dx"] for s in a["payload"]["slices"]) == 12 for a in state.acts)

                wait_for(moved, 30, "No planner-directed movement reached the desktop")
                _, status = http_json(f"http://{listen}/status")
                self.assertEqual(status["active_directive"], DIRECTIVE)
                finish.set()
                wait_for(lambda: state.vm_paused, 15, "Planner completion did not pause the desktop")
                wait_for(lambda: http_json(f"http://{listen}/status")[1]["mode"] == "DONE_QUIET",
                         5, "Coordinator did not acknowledge completion")
                auth, first = requests[0]
                self.assertEqual(auth, "Bearer some-test-key" if authenticated else None)
                self.assertEqual(first["model"], "mock-vision")
                self.assertEqual(first["max_tokens"], planner_max_tokens or 4096)
                self.assertTrue(first["stream"])
                self.assertIn("handoff", [tool["function"]["name"] for tool in first["tools"]])
                parts = first["messages"][-1]["content"]
                self.assertIn({"type": "image_url", "image_url": {"url": FAKE_JPEG_DATA_URL}}, parts)
                self.assertTrue(any(OBJECTIVE in p.get("text", "") for p in parts))
                history = requests[1][1]["messages"]
                call = next(m for m in history if m["role"] == "assistant")["tool_calls"][0]
                result = next(m for m in history if m["role"] == "tool")
                self.assertEqual(call["function"]["name"], "handoff")
                self.assertEqual(result["tool_call_id"], call["id"])
                self.assertIn("handoff accepted", result["content"])
            finally:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGTERM)
                    proc.wait(timeout=10)


if __name__ == "__main__":
    unittest.main()
