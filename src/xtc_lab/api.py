from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any


class WebUIError(RuntimeError):
    pass


def detect_llama_server_port() -> int | None:
    """Detect the port of a running llama-server process."""
    import subprocess as _sp

    # Use ps aux for full command lines (pgrep -af truncates on macOS)
    result = _sp.run(
        ["ps", "aux"],
        capture_output=True, text=True,
    )
    for line in result.stdout.splitlines():
        if "llama-server" not in line and "llama_server" not in line:
            continue
        if "grep" in line:
            continue
        if "--port" in line:
            parts = line.split()
            for i, part in enumerate(parts):
                if part == "--port" and i + 1 < len(parts):
                    try:
                        return int(parts[i + 1])
                    except ValueError:
                        continue
    return None


@dataclass
class WebUIClient:
    base_url: str
    timeout_seconds: float = 300.0

    def __post_init__(self) -> None:
        self.base_url = self.base_url.rstrip("/")

    def _request(self, method: str, path: str, payload: dict[str, Any] | None = None) -> Any:
        data = None
        headers = {}
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"

        request = urllib.request.Request(
            f"{self.base_url}{path}",
            data=data,
            headers=headers,
            method=method,
        )

        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                body = response.read().decode("utf-8")
        except TimeoutError as exc:
            raise WebUIError(
                f"{method} {path} timed out after {self.timeout_seconds:.1f}s"
            ) from exc
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise WebUIError(f"{method} {path} failed with HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise WebUIError(f"{method} {path} failed: {exc}") from exc

        if not body:
            return None

        try:
            return json.loads(body)
        except json.JSONDecodeError as exc:
            raise WebUIError(f"{method} {path} returned invalid JSON: {body[:400]}") from exc


    def health(self) -> dict[str, Any]:
        return self._request("GET", "/v1/internal/health")

    def list_models(self) -> list[str]:
        payload = self._request("GET", "/v1/internal/model/list")
        return payload["model_names"]

    def model_info(self) -> dict[str, Any]:
        return self._request("GET", "/v1/internal/model/info")

    def load_model(
        self,
        model_name: str,
        args: dict[str, Any] | None = None,
        settings: dict[str, Any] | None = None,
    ) -> Any:
        payload = {"model_name": model_name}
        if args:
            payload["args"] = args
        if settings:
            payload["settings"] = settings
        return self._request("POST", "/v1/internal/model/load", payload)

    def chat_completion(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", "/v1/chat/completions", payload)

    def completion(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", "/v1/completions", payload)

    def chat_prompt(self, payload: dict[str, Any]) -> str:
        response = self._request("POST", "/v1/internal/chat-prompt", payload)
        return response["prompt"]

    def embeddings(self, input_texts: list[str]) -> list[list[float]]:
        response = self._request(
            "POST",
            "/v1/embeddings",
            {
                "input": input_texts,
                "encoding_format": "float",
            },
        )
        data = response.get("data", [])
        return [list(item["embedding"]) for item in data]

    def encode(self, text: str) -> list[int]:
        response = self._request("POST", "/v1/internal/encode", {"text": text})
        return list(response["tokens"])

    def decode(self, tokens: list[int]) -> str:
        response = self._request("POST", "/v1/internal/decode", {"tokens": tokens})
        return str(response["text"])

    def logits(self, payload: dict[str, Any]) -> dict[str, float]:  # noqa: C901
        last_error: WebUIError | None = None
        last_response: Any = None
        for attempt in range(5):
            try:
                response = self._request("POST", "/v1/internal/logits", payload)
            except WebUIError as exc:
                last_error = exc
                response = None

            if isinstance(response, dict) and isinstance(response.get("logits"), dict):
                return response["logits"]

            if isinstance(response, dict) and response and all(
                isinstance(value, (int, float)) for value in response.values()
            ):
                return response

            last_response = response
            if attempt < 4:
                time.sleep(0.4 * (attempt + 1))

        if last_error is not None and last_response is None:
            raise WebUIError(
                f"POST /v1/internal/logits failed after 5 attempts: {last_error}"
            ) from last_error

        raise WebUIError(
            f"Unexpected logits response shape after 5 attempts: {last_response!r}"
        )


class LlamaServerClient(WebUIClient):
    """Client that talks directly to llama-server, bypassing text-generation-webui."""

    def health(self) -> dict[str, Any]:
        response = self._request("GET", "/health")
        # llama-server returns {"status": "ok"} already
        if isinstance(response, dict):
            return response
        return {"status": "ok"}

    def list_models(self) -> list[str]:
        return ["direct"]

    def model_info(self) -> dict[str, Any]:
        return {"model_name": "direct-llama-server"}

    def load_model(
        self,
        model_name: str,
        args: dict[str, Any] | None = None,
        settings: dict[str, Any] | None = None,
    ) -> Any:
        # No-op: llama-server loads the model at startup
        return {"status": "ok"}

    def chat_completion(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", "/v1/chat/completions", payload)

    def completion(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", "/v1/completions", payload)

    def chat_prompt(self, payload: dict[str, Any]) -> str:
        raise WebUIError(
            "chat-prompt endpoint not available in direct llama-server mode"
        )

    def embeddings(self, input_texts: list[str]) -> list[list[float]]:
        raise WebUIError(
            "Embeddings not available in direct llama-server mode. "
            "Start llama-server with --embeddings."
        )

    def encode(self, text: str) -> list[int]:
        response = self._request("POST", "/tokenize", {"content": text})
        return list(response["tokens"])

    def decode(self, tokens: list[int]) -> str:
        response = self._request("POST", "/detokenize", {"tokens": tokens})
        return str(response["content"])

    def logits(self, payload: dict[str, Any]) -> dict[str, float]:
        raise WebUIError(
            "Logits endpoint not available in direct llama-server mode. "
            "Use webui for diagnostics."
        )

