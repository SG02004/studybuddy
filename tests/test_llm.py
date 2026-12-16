from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from studybuddy.config import Settings
from studybuddy.core.llm import LLMClient


class _RateLimitError(Exception):
    def __init__(self, message: str = "HTTP 429 rate limited") -> None:
        super().__init__(message)
        self.status_code = 429


class _JudgeVerdict(BaseModel):
    score: int
    reasoning: str


def test_generate_text_uses_groq_and_retries_429(monkeypatch):
    attempts = 0
    sleep_calls: list[float] = []

    class FakeCompletions:
        def create(self, **kwargs):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise _RateLimitError()
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="Grounded answer [1]."))]
            )

    fake_groq_instance = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    monkeypatch.setattr("studybuddy.core.llm.Groq", lambda api_key: fake_groq_instance)

    settings = Settings(_env_file=None, groq_api_key="gsk-test", gemini_api_key=None)
    client = LLMClient(settings, sleep_fn=sleep_calls.append)

    result = client.generate_text("What is RRF?")
    assert result == "Grounded answer [1]."
    assert attempts == 2
    assert len(sleep_calls) == 1


def test_missing_groq_falls_back_to_gemini(monkeypatch):
    calls: list[dict] = []

    class FakeGeminiModels:
        def generate_content(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(text="Gemini fallback answer.")

    fake_gemini_instance = SimpleNamespace(models=FakeGeminiModels())
    monkeypatch.setattr("studybuddy.core.llm.genai.Client", lambda api_key: fake_gemini_instance)

    settings = Settings(_env_file=None, groq_api_key=None, gemini_api_key="gem-key")
    client = LLMClient(settings)
    assert client.generate_text("Explain attention") == "Gemini fallback answer."
    assert calls[0]["model"] == "gemini-3.8-flash"

    no_key_settings = Settings(_env_file=None, groq_api_key=None, gemini_api_key=None)
    no_key_client = LLMClient(no_key_settings)
    with pytest.raises(RuntimeError, match="GROQ_API_KEY|GEMINI_API_KEY"):
        no_key_client.generate_text("Explain attention")


def test_extract_image_markdown_sends_bytes_part(monkeypatch):
    captured: list[dict] = []

    class FakeGeminiModels:
        def generate_content(self, **kwargs):
            captured.append(kwargs)
            return SimpleNamespace(text="# Extracted Slide\n\n- Key formula: $E = mc^2$")

    monkeypatch.setattr(
        "studybuddy.core.llm.genai.Client",
        lambda api_key: SimpleNamespace(models=FakeGeminiModels()),
    )

    settings = Settings(_env_file=None, groq_api_key=None, gemini_api_key="gem-key")
    client = LLMClient(settings)
    md = client.extract_image_markdown(b"\x89PNG\r\n\x1a\n", mime_type="image/png")

    assert "Extracted Slide" in md
    assert len(captured) == 1
    assert captured[0]["model"] == "gemini-3.8-flash"
    contents = captured[0]["contents"]
    assert any(
        getattr(part, "inline_data", None) is not None
        and part.inline_data.mime_type == "image/png"
        and part.inline_data.data == b"\x89PNG\r\n\x1a\n"
        for part in contents
    )


def test_judge_json_parses_pydantic_schema(monkeypatch):
    captured: list[dict] = []

    class FakeGeminiModels:
        def generate_content(self, **kwargs):
            captured.append(kwargs)
            return SimpleNamespace(text='{"score": 5, "reasoning": "Fully grounded."}')

    monkeypatch.setattr(
        "studybuddy.core.llm.genai.Client",
        lambda api_key: SimpleNamespace(models=FakeGeminiModels()),
    )

    settings = Settings(_env_file=None, groq_api_key=None, gemini_api_key="gem-key")
    client = LLMClient(settings)
    verdict = client.judge_json("Score this answer.", schema=_JudgeVerdict)

    assert verdict == _JudgeVerdict(score=5, reasoning="Fully grounded.")
    config = captured[0]["config"]
    assert config.response_mime_type == "application/json"
    assert config.response_json_schema == _JudgeVerdict.model_json_schema()


def test_stream_text_yields_tokens(monkeypatch):
    class FakeCompletions:
        def create(self, **kwargs):
            assert kwargs["stream"] is True
            return iter(
                [
                    SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Hello "))]),
                    SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=None))]),
                    SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="world!"))]),
                ]
            )

    fake_groq_instance = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    monkeypatch.setattr("studybuddy.core.llm.Groq", lambda api_key: fake_groq_instance)

    settings = Settings(_env_file=None, groq_api_key="gsk-test", gemini_api_key=None)
    client = LLMClient(settings)
    tokens = list(client.stream_text("Say hi"))
    assert tokens == ["Hello ", "world!"]
