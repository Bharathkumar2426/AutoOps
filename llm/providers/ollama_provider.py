"""ollama_provider.py - Local LLM Integration via Ollama REST API.

AutoOps AI - Phase 6: LLM Engineering (Subphase 6.2)

Provides:
- OllamaProvider: Local provider connecting to an Ollama daemon (e.g. llama3.1:8b, mistral:7b, qwen2.5-coder:7b).
- Zero mandatory external dependencies: Built on Python standard library (urllib.request and json).
- Client injection support for offline testing and mocking.
- Clear diagnostics for connection failures (daemon not running) and missing models.
- NEVER downloads models automatically.
"""

import json
import time
import urllib.request
import urllib.error
from typing import Optional, Any, Dict, List, Callable

from .base import (
    BaseLLMProvider,
    LLMRequest,
    LLMResponse,
    UsageInfo,
    FinishReason,
    TimeoutError,
    ModelNotFoundError,
    ProviderUnavailableError,
    InvalidRequestError,
    ProviderError,
    ChatMessage,
)
from .config import ProviderConfig
from ..fundamentals.generation_config import GenerationConfig


class OllamaProvider(BaseLLMProvider):
    """
    Adapter for local LLM inference using Ollama's HTTP REST API (/api/chat).
    """

    DEFAULT_BASE_URL = "http://localhost:11434"
    DEFAULT_MODEL = "llama3.1:8b"

    def __init__(
        self,
        config: Optional[ProviderConfig] = None,
        http_client: Optional[Callable[[str, Dict[str, Any], float], Dict[str, Any]]] = None
    ):
        """
        Args:
            config: ProviderConfig containing base_url, model, timeout.
            http_client: Optional custom callable taking (url, payload_dict, timeout_seconds)
                         and returning parsed response dict, useful for dependency injection and mocking.
        """
        cfg = config or ProviderConfig(
            provider="ollama",
            model=self.DEFAULT_MODEL,
            base_url=self.DEFAULT_BASE_URL
        )
        super().__init__(name="ollama", config=cfg)
        self._http_client = http_client

    @property
    def base_url(self) -> str:
        url = self.config.base_url or self.DEFAULT_BASE_URL
        return url.rstrip("/")

    def check_availability(self) -> bool:
        """
        Checks if configuration is valid. Does not make blocking network calls by default.
        """
        return bool(self.base_url and self.config.model)

    def ping(self, timeout: float = 2.0) -> bool:
        """
        Actively checks if the Ollama daemon is reachable by querying /api/version.
        Only called when explicitly requested by user or diagnostic health check.
        """
        if self._http_client is not None:
            return True
        try:
            req = urllib.request.Request(f"{self.base_url}/api/version", method="GET")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.status == 200
        except Exception:
            return False

    def _send_request(self, endpoint: str, payload: Dict[str, Any], timeout: float) -> Dict[str, Any]:
        """Sends an HTTP POST request to Ollama endpoint and returns parsed JSON."""
        if self._http_client is not None:
            return self._http_client(endpoint, payload, timeout)

        url = f"{self.base_url}{endpoint}"
        data_bytes = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}

        req = urllib.request.Request(url, data=data_bytes, headers=headers, method="POST")

        try:
            with urllib.request.urlopen(req, timeout=timeout) as response:
                resp_bytes = response.read()
                return json.loads(resp_bytes.decode("utf-8"))
        except urllib.error.HTTPError as http_err:
            body = ""
            try:
                body = http_err.read().decode("utf-8")
            except Exception:
                pass
            if http_err.code == 404:
                raise ModelNotFoundError(
                    f"Model '{payload.get('model')}' was not found in Ollama at '{self.base_url}'. "
                    f"To pull this model, run: ollama pull {payload.get('model')}. Details: {body}",
                    provider=self.name,
                    model=payload.get("model"),
                    original_error=http_err
                )
            elif http_err.code == 400:
                raise InvalidRequestError(
                    f"Ollama bad request: {http_err.reason}. {body}",
                    provider=self.name,
                    model=payload.get("model"),
                    original_error=http_err
                )
            else:
                raise ProviderError(
                    f"Ollama HTTP error {http_err.code}: {http_err.reason}. {body}",
                    provider=self.name,
                    model=payload.get("model"),
                    original_error=http_err
                )
        except urllib.error.URLError as url_err:
            reason_str = str(url_err.reason)
            if "timed out" in reason_str.lower():
                raise TimeoutError(
                    f"Ollama request to '{url}' timed out after {timeout} seconds.",
                    provider=self.name,
                    model=payload.get("model"),
                    original_error=url_err
                )
            else:
                raise ProviderUnavailableError(
                    f"Unable to connect to Ollama daemon at '{self.base_url}'. "
                    f"Ensure Ollama is installed and running locally with 'ollama serve'. "
                    f"Connection reason: {reason_str}",
                    provider=self.name,
                    model=payload.get("model"),
                    original_error=url_err
                )
        except TimeoutError:
            raise
        except Exception as exc:
            if "timed out" in str(exc).lower():
                raise TimeoutError(
                    f"Ollama request timed out after {timeout} seconds: {exc}",
                    provider=self.name,
                    model=payload.get("model"),
                    original_error=exc
                )
            raise ProviderError(
                f"Unexpected error communicating with Ollama: {exc}",
                provider=self.name,
                model=payload.get("model"),
                original_error=exc
            )

    def generate(self, request: LLMRequest) -> LLMResponse:
        """Executes a chat generation request against the local Ollama API."""
        model = request.model or self.config.model or self.DEFAULT_MODEL
        gen_cfg = request.config or self.config.default_generation_config
        timeout = request.timeout or self.config.timeout or 30.0

        messages = [m.to_dict() for m in request.get_messages()]
        if not messages:
            raise InvalidRequestError("Request contains no prompt or messages.", provider=self.name, model=model)

        # Build options mapping
        options: Dict[str, Any] = {}
        if gen_cfg:
            if isinstance(gen_cfg, GenerationConfig):
                options["temperature"] = gen_cfg.temperature
                if gen_cfg.top_p is not None:
                    options["top_p"] = gen_cfg.top_p
                if gen_cfg.top_k is not None:
                    options["top_k"] = gen_cfg.top_k
                if gen_cfg.max_output_tokens:
                    options["num_predict"] = gen_cfg.max_output_tokens
                if gen_cfg.stop_sequences:
                    options["stop"] = gen_cfg.stop_sequences
            elif isinstance(gen_cfg, dict):
                options.update(gen_cfg)

        payload: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
        }
        if options:
            payload["options"] = options

        start_time = time.perf_counter()
        raw_response = self._send_request("/api/chat", payload, timeout=timeout)
        latency = time.perf_counter() - start_time

        # Extract normalized response
        try:
            msg_obj = raw_response.get("message", {})
            text = msg_obj.get("content", "")
            if not text and "response" in raw_response:
                text = raw_response.get("response", "")

            finish_reason = raw_response.get("done_reason", FinishReason.STOP.value)
            if finish_reason == "stop":
                finish_reason = FinishReason.STOP.value
            elif finish_reason == "length":
                finish_reason = FinishReason.LENGTH.value

            usage = None
            prompt_eval_count = raw_response.get("prompt_eval_count")
            eval_count = raw_response.get("eval_count")
            if prompt_eval_count is not None or eval_count is not None:
                tot = None
                if prompt_eval_count is not None and eval_count is not None:
                    tot = prompt_eval_count + eval_count
                usage = UsageInfo(
                    input_tokens=prompt_eval_count,
                    output_tokens=eval_count,
                    total_tokens=tot
                )

            return LLMResponse(
                text=text,
                provider=self.name,
                model=model,
                usage=usage,
                finish_reason=str(finish_reason),
                latency_seconds=latency,
                metadata={
                    "total_duration": raw_response.get("total_duration"),
                    "load_duration": raw_response.get("load_duration"),
                },
                raw_response=raw_response
            )
        except Exception as parse_err:
            raise ProviderError(
                f"Failed to parse Ollama response: {parse_err}",
                provider=self.name,
                model=model,
                original_error=parse_err
            )
