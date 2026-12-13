"""Translators: a list of texts in, the same list translated out.

GeminiTranslator (default) uses the configured chat model (free Gemini tier)
with a prompt that returns a JSON array, so one request translates many
paragraphs at once (fewer requests = stays inside free-tier rate limits) and
the model sees the surrounding paragraphs, which keeps terminology
consistent. Batches are capped by item count and characters so a long PDF
becomes several requests.

If the model returns something that is not a JSON array of the right length,
the batch is retried item by item, so one bad reply can't shift the
translations onto the wrong paragraphs.
"""

from __future__ import annotations

import json
import re
from typing import Protocol

from app.rag.chain import load_prompt, message_text

LANGUAGE_NAMES = {
    "ar": "Arabic", "bg": "Bulgarian", "cs": "Czech", "da": "Danish", "de": "German",
    "el": "Greek", "en": "English", "es": "Spanish", "et": "Estonian", "fi": "Finnish",
    "fr": "French", "hi": "Hindi", "hr": "Croatian", "hu": "Hungarian", "id": "Indonesian",
    "it": "Italian", "ja": "Japanese", "ko": "Korean", "lt": "Lithuanian", "lv": "Latvian",
    "mr": "Marathi", "nl": "Dutch", "no": "Norwegian", "pl": "Polish", "pt": "Portuguese",
    "ro": "Romanian", "ru": "Russian", "sk": "Slovak", "sl": "Slovenian", "sv": "Swedish",
    "tr": "Turkish", "uk": "Ukrainian", "vi": "Vietnamese", "zh": "Chinese (Simplified)",
}  # fmt: skip

MAX_ITEMS = 40
MAX_CHARS = 6000


class Translator(Protocol):
    def translate(self, texts: list[str], target: str, source: str = "en") -> list[str]: ...


def language_name(code: str) -> str:
    return LANGUAGE_NAMES.get(code.lower(), code)


def batches(texts: list[str], max_items: int = MAX_ITEMS, max_chars: int = MAX_CHARS):
    """Split into consecutive batches by item count and total characters."""
    batch: list[int] = []
    size = 0
    for i, t in enumerate(texts):
        if batch and (len(batch) >= max_items or size + len(t) > max_chars):
            yield batch
            batch, size = [], 0
        batch.append(i)
        size += len(t)
    if batch:
        yield batch


def parse_json_array(reply: str, count: int) -> list[str] | None:
    reply = re.sub(r"^```(?:json)?\s*|\s*```$", "", reply.strip())
    try:
        data = json.loads(reply)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, list) or len(data) != count:
        return None
    return [str(x) for x in data]


class LLMTranslator:
    def __init__(self, llm):
        self.llm = llm

    def _ask(self, texts: list[str], target: str, source: str) -> list[str] | None:
        prompt = load_prompt("translate.md").format(
            source=language_name(source),
            target=language_name(target),
            count=len(texts),
            texts=json.dumps(texts, ensure_ascii=False, indent=0),
        )
        return parse_json_array(message_text(self.llm.invoke(prompt)), len(texts))

    def translate(self, texts: list[str], target: str, source: str = "en") -> list[str]:
        out = list(texts)
        for idx in batches(texts):
            chunk = [texts[i] for i in idx]
            result = self._ask(chunk, target, source)
            if result is None:  # retry one by one so a bad reply can't misalign paragraphs
                result = [(self._ask([t], target, source) or [t])[0] for t in chunk]
            for i, translated in zip(idx, result, strict=True):
                out[i] = translated
        return out
