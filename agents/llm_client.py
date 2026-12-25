import json
import os
import socket
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from email.utils import parsedate_to_datetime


class LLMClientError(Exception):
    def __init__(self, message: str, *, retryable: bool = True, retry_after: float = 0):
        super().__init__(message)
        self.retryable = retryable
        self.retry_after = retry_after


def retry_after_seconds(header: str | None) -> float:
    """Retry-After can be a number of seconds or an HTTP date."""
    if not header:
        return 0
    header = header.strip()
    try:
        if header.isdecimal():
            return int(header)
        return max(0, parsedate_to_datetime(header).timestamp() - time.time())
    except (ValueError, TypeError, OverflowError, OSError):
        return 0


class RequestPacer:
    """Space request starts across both roles in one serial experiment."""
    def __init__(self, interval: float):
        self.interval = interval
        self.next_request = 0.0

    def wait(self):
        delay = self.next_request - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        self.next_request = time.monotonic() + self.interval


def is_number(value) -> bool:
    """True for int and float values; bool is rejected even though it is an int subclass"""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


class GenerationParams:
    """Sampling parameters of one LLM call. Kept separate from the client so they can be swept per experiment"""
    def __init__(self, temperature: float, max_tokens: int | None = None, seed: int | None = None,
                 top_p: float | None = None, reasoning: bool | None = None):
        if not is_number(temperature):
            raise ValueError(f"temperature has to be a number. Got: {temperature!r}")

        if temperature < 0:
            raise ValueError(f"temperature has to be non-negative. Got: {temperature}")

        if max_tokens is not None and (not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens <= 0):
            raise ValueError(f"max_tokens has to be a positive integer when set. Got: {max_tokens!r}")

        if top_p is not None and (not is_number(top_p) or not 0.0 < top_p <= 1.0):
            raise ValueError(f"top_p has to be a number in (0, 1] when set. Got: {top_p!r}")

        if reasoning is not None and not isinstance(reasoning, bool):
            raise ValueError("reasoning must be a boolean when set")

        self.reasoning = reasoning
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.seed = seed
        self.top_p = top_p


class ProviderSpec:
    """How a provider name maps to a client class and to its connection defaults"""
    def __init__(self, client_class: type["LLMClient"], default_base_url: str | None, requires_token: bool):
        self.client_class = client_class
        self.default_base_url = default_base_url
        self.requires_token = requires_token


class LLMSettings:
    """Connection settings for one LLM role: model name plus provider credentials from the environment"""
    def __init__(
        self,
        model_name: str,
        provider: str,
        token: str | None = None,
        base_url: str | None = None
    ):
        if not model_name:
            raise ValueError("model_name has to be a non-empty string")

        if not provider:
            raise ValueError("provider has to be a non-empty string")

        self.model_name = model_name
        self.provider = provider
        self.token = token or None
        self.base_url = base_url or None

    @classmethod
    def from_env(cls, provider: str, model_name: str) -> "LLMSettings":
        """
        Resolve credentials for a provider from {PROVIDER}_LLM_TOKEN and {PROVIDER}_LLM_BASE_URL,
        e.g. OPENAI_LLM_TOKEN or OLLAMA_LLM_BASE_URL. The base URL falls back to the provider default
        """
        spec = get_provider_spec(provider)
        prefix = f"{provider.upper()}_LLM"

        token = os.environ.get(f"{prefix}_TOKEN", "").strip() or None
        base_url = os.environ.get(f"{prefix}_BASE_URL", "").strip() or spec.default_base_url

        if spec.requires_token and token is None:
            raise ValueError(f"Missing required environment variable {prefix}_TOKEN for provider {provider!r}. Set it in .env (see .env.example)")

        if base_url is None:
            raise ValueError(f"Provider {provider!r} has no default endpoint. Set {prefix}_BASE_URL in .env")

        return cls(model_name=model_name, provider=provider, token=token, base_url=base_url)


class LLMClient(ABC):
    """Provider-independent LLM client with a retry loop around a single abstract request method"""
    def __init__(
        self,
        settings: LLMSettings,
        timeout: float = 60.0,
        max_retries: int = 2,
        retry_delay: float = 1.0
    ):
        if timeout <= 0:
            raise ValueError("timeout has to be positive")

        if max_retries < 0:
            raise ValueError("max_retries has to be non-negative")

        if retry_delay < 0:
            raise ValueError("retry_delay has to be non-negative")

        self.settings = settings
        self.timeout = timeout
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.pacer: RequestPacer | None = None
        self.last_usage = {}
        self.last_provider = None

    @property
    def model_name(self) -> str:
        return self.settings.model_name

    def generate(self, prompt: str, params: GenerationParams) -> str:
        """Send the prompt to the model, retrying failed requests, and return the response text"""
        last_error = None

        for attempt in range(self.max_retries + 1):
            if self.pacer is not None:
                self.pacer.wait()
            try:
                return self.send_request(prompt, params)
            except LLMClientError as error:
                if not error.retryable:
                    raise
                last_error = error

                if attempt < self.max_retries:
                    time.sleep(max(self.retry_delay * 2**attempt, error.retry_after))

        raise LLMClientError(
            f"LLM request for model {self.settings.model_name} failed after {self.max_retries + 1} attempts. "
            f"Last error: {last_error}"
        )

    @abstractmethod
    def send_request(self, prompt: str, params: GenerationParams) -> str:
        """Perform one API request and return the response text. Raises LLMClientError on failure"""
        pass


class OpenAICompatibleClient(LLMClient):
    """
    Client for any endpoint speaking the OpenAI chat completions protocol:
    OpenAI itself, Ollama, vLLM, llama.cpp server, LM Studio and similar local servers
    """
    def build_request(self, prompt: str, params: GenerationParams) -> tuple[str, dict[str, str], dict]:
        """Return the URL, headers and JSON body of one chat completion request"""
        if self.settings.base_url is None:
            raise LLMClientError("A base URL is required for the LLM provider")

        url = self.settings.base_url.rstrip("/") + "/chat/completions"

        headers = {"Content-Type": "application/json"}
        if self.settings.token:
            headers["Authorization"] = f"Bearer {self.settings.token}"

        body = {
            "model": self.settings.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": params.temperature,
        }

        for field in ("max_tokens", "seed", "top_p"):
            value = getattr(params, field)
            if value is not None:
                body[field] = value

        if params.reasoning is not None:
            body["reasoning"] = {"enabled": params.reasoning}

        return url, headers, body

    def send_request(self, prompt: str, params: GenerationParams) -> str:
        url, headers, body = self.build_request(prompt, params)
        request = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")

        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw_body = response.read().decode("utf-8")
        except urllib.error.HTTPError as error:
            with error:
                retry_after = retry_after_seconds(error.headers.get("Retry-After") if error.headers else None)
            raise LLMClientError(
                f"HTTP {error.code} for model {self.model_name}",
                retryable=error.code in (408, 429, 500, 502, 503, 504),
                retry_after=retry_after,
            ) from None
        except urllib.error.URLError as error:
            raise LLMClientError(f"Network error for {url}: {error.reason}")
        except (TimeoutError, socket.timeout):
            raise LLMClientError(f"Request to {url} timed out after {self.timeout} seconds")

        return self.parse_body(raw_body)

    def parse_body(self, raw_body: str) -> str:
        """Extract the assistant message text from a chat completions payload"""
        try:
            payload = json.loads(raw_body)
        except json.JSONDecodeError as error:
            raise LLMClientError(f"Invalid JSON in API response: {error}")

        try:
            content = payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            raise LLMClientError("Unexpected API response structure") from None

        if not isinstance(content, str):
            raise LLMClientError(f"API response content is not a string: {content!r}")

        self.last_usage = payload.get("usage") or {}
        self.last_provider = payload.get("provider")
        return content


# Provider registry. Every entry maps a provider name to a client class and its defaults;
# a new adapter (for example an in-process transformers backend) is registered by adding one entry
PROVIDERS: dict[str, ProviderSpec] = {
    "openai": ProviderSpec(OpenAICompatibleClient, "https://api.openai.com/v1", requires_token=True),
    "openai_compatible": ProviderSpec(OpenAICompatibleClient, None, requires_token=False),
    "ollama": ProviderSpec(OpenAICompatibleClient, "http://localhost:11434/v1", requires_token=False),
    "vllm": ProviderSpec(OpenAICompatibleClient, "http://localhost:8000/v1", requires_token=False),
}

DEFAULT_PROVIDER = "openai"


def get_provider_spec(provider: str) -> ProviderSpec:
    if provider not in PROVIDERS:
        raise ValueError(f"Unknown LLM provider: {provider!r}. Supported providers: {sorted(PROVIDERS)}")

    return PROVIDERS[provider]


def create_llm_client(
    settings: LLMSettings,
    timeout: float = 60.0,
    max_retries: int = 2,
    retry_delay: float = 1.0
) -> LLMClient:
    """Create the client registered for the provider in the settings"""
    spec = get_provider_spec(settings.provider)

    return spec.client_class(
        settings=settings,
        timeout=timeout,
        max_retries=max_retries,
        retry_delay=retry_delay
    )
