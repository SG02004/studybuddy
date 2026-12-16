"""Provider adapter for Groq text/streaming and Gemini Vision/structured JSON."""

import time
from collections.abc import Callable, Iterator
from typing import Any, TypeVar

from google import genai
from google.genai import types
from groq import Groq, RateLimitError
from pydantic import BaseModel

from studybuddy.config import Settings

T = TypeVar("T", bound=BaseModel)

DEFAULT_VISION_PROMPT = (
    "Transcribe all visible text verbatim, format mathematical equations in LaTeX, "
    "convert tables to clean Markdown tables, and concisely describe any diagrams, "
    "architecture figures, or charts."
)


def _is_rate_limit_error(exc: Exception) -> bool:
    """Return True if an exception represents an HTTP 429 rate-limit error."""
    if isinstance(exc, RateLimitError):
        return True
    if getattr(exc, "status_code", None) == 429 or getattr(exc, "code", None) == 429:
        return True
    return "429" in str(exc)


class LLMClient:
    """Thin, transparent adapter over Groq and Google GenAI SDKs."""

    def __init__(
        self,
        settings: Settings,
        *,
        groq_client: Any | None = None,
        gemini_client: Any | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        max_retries: int = 3,
        base_delay: float = 1.0,
    ) -> None:
        self.settings = settings
        self._groq_client = groq_client
        self._gemini_client = gemini_client
        self._sleep = sleep_fn
        self._max_retries = max_retries
        self._base_delay = base_delay

    def _has_groq(self) -> bool:
        return self._groq_client is not None or bool(self.settings.groq_api_key)

    def _has_gemini(self) -> bool:
        return self._gemini_client is not None or bool(self.settings.gemini_api_key)

    def _get_groq(self) -> Any:
        if self._groq_client is None:
            if not self.settings.groq_api_key:
                raise RuntimeError("GROQ_API_KEY is not configured.")
            self._groq_client = Groq(api_key=self.settings.groq_api_key)
        return self._groq_client

    def _get_gemini(self) -> Any:
        if self._gemini_client is None:
            if not self.settings.gemini_api_key:
                raise RuntimeError("GEMINI_API_KEY is not configured.")
            self._gemini_client = genai.Client(api_key=self.settings.gemini_api_key)
        return self._gemini_client

    def _with_retry(self, fn: Callable[[], Any]) -> Any:
        """Execute `fn` with bounded exponential backoff on HTTP 429 responses."""
        for attempt in range(self._max_retries):
            try:
                return fn()
            except Exception as exc:
                is_last = attempt >= self._max_retries - 1
                if not _is_rate_limit_error(exc) or is_last:
                    raise
                self._sleep(self._base_delay * (2**attempt))

    def _use_gemini_for_text(self, model: str | None) -> bool:
        if model and model.startswith("gemini") and self._has_gemini():
            return True
        if self._has_groq():
            return False
        if self._has_gemini():
            return True
        raise RuntimeError(
            "Neither GROQ_API_KEY nor GEMINI_API_KEY is configured for text generation."
        )

    def generate_text(
        self,
        prompt: str,
        system_prompt: str | None = None,
        model: str | None = None,
        temperature: float = 0.2,
    ) -> str:
        """Generate a text completion using Groq (default) or Gemini fallback."""
        if self._use_gemini_for_text(model):
            gemini_model = model if (model and model.startswith("gemini")) else self.settings.gemini_model
            config = types.GenerateContentConfig(
                temperature=temperature,
                system_instruction=system_prompt,
            )
            response = self._with_retry(
                lambda: self._get_gemini().models.generate_content(
                    model=gemini_model,
                    contents=prompt,
                    config=config,
                )
            )
            return (response.text or "").strip()

        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        groq_model = model or self.settings.groq_default_model
        response = self._with_retry(
            lambda: self._get_groq().chat.completions.create(
                model=groq_model,
                messages=messages,
                temperature=temperature,
            )
        )
        return (response.choices[0].message.content or "").strip()

    def stream_text(
        self,
        prompt: str,
        system_prompt: str | None = None,
        model: str | None = None,
        temperature: float = 0.2,
    ) -> Iterator[str]:
        """Stream text tokens from Groq (default) or Gemini fallback."""
        if self._use_gemini_for_text(model):
            gemini_model = model if (model and model.startswith("gemini")) else self.settings.gemini_model
            config = types.GenerateContentConfig(
                temperature=temperature,
                system_instruction=system_prompt,
            )
            stream = self._with_retry(
                lambda: self._get_gemini().models.generate_content_stream(
                    model=gemini_model,
                    contents=prompt,
                    config=config,
                )
            )
            for chunk in stream:
                if getattr(chunk, "text", None):
                    yield chunk.text
            return

        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        groq_model = model or self.settings.groq_default_model
        stream = self._with_retry(
            lambda: self._get_groq().chat.completions.create(
                model=groq_model,
                messages=messages,
                temperature=temperature,
                stream=True,
            )
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta

    def extract_image_markdown(
        self,
        image_bytes: bytes,
        mime_type: str = "image/png",
        prompt: str | None = None,
    ) -> str:
        """Transcribe text, equations, tables, and diagrams from an image via Gemini Vision."""
        image_part = types.Part.from_bytes(data=image_bytes, mime_type=mime_type)
        instruction = prompt or DEFAULT_VISION_PROMPT

        response = self._with_retry(
            lambda: self._get_gemini().models.generate_content(
                model=self.settings.gemini_model,
                contents=[instruction, image_part],
            )
        )
        return (response.text or "").strip()

    def judge_json(
        self,
        prompt: str,
        schema: type[T],
        system_prompt: str | None = None,
    ) -> T:
        """Run structured JSON evaluation against a Pydantic schema using Gemini."""
        config = types.GenerateContentConfig(
            temperature=0.0,
            system_instruction=system_prompt,
            response_mime_type="application/json",
            response_json_schema=schema.model_json_schema(),
        )
        response = self._with_retry(
            lambda: self._get_gemini().models.generate_content(
                model=self.settings.gemini_model,
                contents=prompt,
                config=config,
            )
        )
        return schema.model_validate_json(response.text or "{}")
