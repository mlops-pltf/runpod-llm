"""vLLM parser flags per model family, so tool calls and thinking come back as structured fields."""

from __future__ import annotations

# (substring of the lower-cased model id, tool-call parser, reasoning parser). First match wins.
_FAMILIES: list[tuple[str, str | None, str | None]] = [
    ("qwen3-coder", "qwen3_coder", None),
    ("qwen3", "hermes", "qwen3"),
    ("qwq", "hermes", "deepseek_r1"),
    ("qwen2.5", "hermes", None),
    ("deepseek-r1", None, "deepseek_r1"),
    ("deepseek-v3", "deepseek_v3", None),
    ("llama-4", "llama4_pythonic", None),
    ("llama-3", "llama3_json", None),
    ("mistral", "mistral", None),
    ("hermes", "hermes", None),
]


def parsers_for(model: str) -> tuple[str | None, str | None]:
    """Tool-call and reasoning parser for a Hugging Face model id; (None, None) if the family is unknown."""
    name = model.lower()
    for key, tool, reasoning in _FAMILIES:
        if key in name:
            return tool, reasoning
    return None, None
