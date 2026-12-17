"""HTTP client for the OpenSkydive motor server (SASH, OpenAI-compatible)."""

from __future__ import annotations

import base64
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import requests

from .protocol import build_system_prompt


class MotorError(RuntimeError):
    """The motor server is unreachable or returned an unusable response."""


@dataclass(frozen=True)
class MotorReply:
    text: str
    latency_ms: float


class MotorClient:
    """Talks to one motor server.

    The server is stateful: it keeps the episode's frames and actions in its KV
    cache and expects one client at a time. Call :meth:`reset` when a new
    episode starts.
    """

    def __init__(self, url: str, *, timeout_s: float = 30.0, api_key: str = "") -> None:
        self.url = url.rstrip("/")
        self.timeout_s = timeout_s
        self._session = requests.Session()
        if api_key:
            self._session.headers["Authorization"] = f"Bearer {api_key}"

    def health(self) -> Dict[str, Any]:
        try:
            resp = self._session.get(f"{self.url}/health", timeout=5.0)
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            raise MotorError(f"motor not reachable at {self.url}: {exc}") from exc
        if not isinstance(data, dict) or data.get("status") != "ok":
            raise MotorError(f"motor at {self.url} is not healthy: {data!r}")
        return data

    def reset(self) -> None:
        """Clear the server's episode context."""
        try:
            resp = self._session.post(f"{self.url}/reset", timeout=10.0)
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            raise MotorError(f"motor reset failed: {exc}") from exc
        if not isinstance(data, dict) or data.get("status") != "ok":
            raise MotorError(f"motor reset returned {data!r}")

    def act(
        self,
        frame_jpeg: bytes,
        objective: str,
        *,
        hint: Optional[str] = None,
        action_only: bool = False,
    ) -> MotorReply:
        """Send the current frame and get the next 200 ms action chunk.

        ``hint`` is optional short guidance for this step (for example a planner
        directive). ``action_only`` skips the model's adaptive thinking.
        """
        image_url = "data:image/jpeg;base64," + base64.b64encode(frame_jpeg).decode("ascii")
        content: List[Dict[str, Any]] = [{"type": "image_url", "image_url": {"url": image_url}}]
        if hint:
            content.append({"type": "text", "text": hint})
        payload: Dict[str, Any] = {
            "messages": [
                {"role": "system", "content": build_system_prompt(objective)},
                {"role": "user", "content": content},
            ],
            "max_tokens": 64 if action_only else 384,
            "stream": False,
        }
        if action_only:
            payload["action_only"] = True
        t0 = time.perf_counter()
        try:
            resp = self._session.post(
                f"{self.url}/v1/chat/completions", json=payload, timeout=self.timeout_s)
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            raise MotorError(f"motor request failed: {exc}") from exc
        latency_ms = (time.perf_counter() - t0) * 1000.0
        try:
            text = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise MotorError(f"unexpected motor response shape: {str(data)[:200]}") from exc
        return MotorReply(text=str(text or "").strip(), latency_ms=latency_ms)
