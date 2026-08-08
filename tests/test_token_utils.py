from types import SimpleNamespace

import pytest

import token_utils
from token_utils import (
    COMPRESSION_INSTRUCTIONS,
    COMPRESSION_MODEL,
    CONTEXT_LIMIT,
    CompressionResult,
    TokenBreakdown,
    build_breakdown,
    build_client,
    compress_prompt,
    compress_system_prompt,
    count_tokens,
    get_encoder,
    limit_percentage,
)


class WordEncoder:
    """Deterministic stand-in for a tiktoken encoding: one token per word."""

    def encode(self, text):
        return text.split()


class RecordingClient:
    def __init__(self, content="short prompt"):
        self.content = content
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        message = SimpleNamespace(content=self.content)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


@pytest.fixture
def encoder():
    return WordEncoder()


def test_count_tokens_counts_each_token(encoder):
    assert count_tokens(encoder, "one two three") == 3


@pytest.mark.parametrize("text", ["", None])
def test_count_tokens_handles_empty_and_none(encoder, text):
    assert count_tokens(encoder, text) == 0


def test_build_breakdown_sums_each_field(encoder):
    breakdown = build_breakdown(encoder, "a b", "c", "d e f")
    assert (breakdown.system, breakdown.history, breakdown.message) == (2, 1, 3)
    assert breakdown.total == 6


def test_build_breakdown_with_all_fields_missing(encoder):
    breakdown = build_breakdown(encoder, None, None, None)
    assert breakdown == TokenBreakdown(system=0, history=0, message=0)
    assert breakdown.total == 0


@pytest.mark.parametrize(
    ("total", "limit", "expected"),
    [
        (0, CONTEXT_LIMIT, 0.0),
        (CONTEXT_LIMIT, CONTEXT_LIMIT, 100.0),
        (CONTEXT_LIMIT * 2, CONTEXT_LIMIT, 200.0),
        (1, 3, 33.3),
        (2, 3, 66.7),
    ],
)
def test_limit_percentage(total, limit, expected):
    assert limit_percentage(total, limit) == expected


def test_limit_percentage_defaults_to_context_limit():
    assert limit_percentage(CONTEXT_LIMIT // 2) == 50.0


@pytest.mark.parametrize("limit", [0, -1])
def test_limit_percentage_rejects_non_positive_limit(limit):
    with pytest.raises(ValueError):
        limit_percentage(10, limit)


def test_compress_prompt_returns_message_content():
    client = RecordingClient(content="tight prompt")
    assert compress_prompt(client, "a long prompt") == "tight prompt"


def test_compress_prompt_sends_expected_request():
    client = RecordingClient()
    compress_prompt(client, "verbose prompt")
    (call,) = client.calls
    assert call["model"] == COMPRESSION_MODEL
    system_message, user_message = call["messages"]
    assert system_message == {"role": "system", "content": COMPRESSION_INSTRUCTIONS}
    assert user_message["role"] == "user"
    assert "<prompt>\nverbose prompt\n</prompt>" in user_message["content"]


def test_compress_prompt_honours_model_override():
    client = RecordingClient()
    compress_prompt(client, "prompt", model="other-model")
    assert client.calls[0]["model"] == "other-model"


def test_compress_prompt_propagates_client_errors():
    client = RecordingClient()

    def boom(**kwargs):
        raise RuntimeError("api down")

    client.chat.completions.create = boom
    with pytest.raises(RuntimeError, match="api down"):
        compress_prompt(client, "prompt")


def test_compress_system_prompt_reports_savings(encoder):
    client = RecordingClient(content="two words")
    result = compress_system_prompt(client, encoder, "one two three four")
    assert result == CompressionResult(text="two words", before=4, after=2)
    assert result.saved == 2


def test_compress_system_prompt_saved_is_negative_when_output_grows(encoder):
    result = compress_system_prompt(RecordingClient(content="a b c"), encoder, "a")
    assert result.saved == -2


def test_compress_system_prompt_passes_model_through(encoder):
    client = RecordingClient()
    compress_system_prompt(client, encoder, "prompt", model="tiny-model")
    assert client.calls[0]["model"] == "tiny-model"


def test_get_encoder_uses_default_encoding(monkeypatch):
    seen = []
    monkeypatch.setattr(
        token_utils.tiktoken,
        "get_encoding",
        lambda name: seen.append(name) or "encoder",
    )
    assert get_encoder() == "encoder"
    assert get_encoder("p50k_base") == "encoder"
    assert seen == [token_utils.DEFAULT_ENCODING, "p50k_base"]


def test_build_client_passes_api_key(monkeypatch):
    monkeypatch.setattr(token_utils, "Groq", lambda api_key: {"api_key": api_key})
    assert build_client("secret-key") == {"api_key": "secret-key"}
