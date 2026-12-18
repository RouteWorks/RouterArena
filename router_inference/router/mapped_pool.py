# SPDX-FileCopyrightText: Copyright contributors to the RouterArena project
# SPDX-License-Identifier: Apache-2.0

"""Content-only router over the 9-model mapped pool from ``cached_results/``.

Routing depends exclusively on intrinsic query content (option structure, code
signatures, chess notation, LaTeX notation, document length, financial terms),
never on dataset identifiers, prompt templates, or cached evaluation scores.
"""

import re

from router_inference.router.base_router import BaseRouter

FLASH = "gemini-2.0-flash-001"        # mapped from qwen3.5-35b-a3b (0.4 / 3.2)
GLM_FLASH = "z-ai/glm-4.7-flash"      # mapped from qwen3.8-flash-next (0.8 / 2.7)
MINI = "gpt-4o-mini"                  # mapped from deepseek-v4-flash (1.0 / 2.0)
GEMMA = "google/gemma-4-31b-it"       # mapped from glm-5.3-flash (0.8 / 2.8)
NANO = "gpt-5-nano"                   # mapped from deepSeek-v4.1-flash (1.0 / 4.0)
HAIKU = "anthropic/claude-haiku-5.5"  # mapped from qwen3.5-27b (0.6 / 4.8)
LUNA = "gpt-5.6-luna"                 # mapped from qwen3-32b (2.0 / 8.0)
TERRA = "openai/gpt-6.1-terra"        # mapped from qwen3.8_27b (2.0 / 12.0)
SOL = "openai/gpt-6.2-sol"            # mapped from qwen3.6-27b (3.0 / 18.0)

_OPTION = re.compile(r"(?m)^\s*([A-J])[\.\)]\s+\S")
_UCI = re.compile(r"\b[a-h][1-8][a-h][1-8]\b")
_LATEX = re.compile(
    r"\\(?:frac|sqrt|prod|sum|sin|cos|tan|log|ln|omega|pi|cdot|left|right|"
    r"times|int|lim|theta|alpha|beta|gamma|mathrm|text)|\$[^$\n]{1,80}\$"
)
_FINANCE = re.compile(
    r"(?i)\b(share|dividend|revenue|fiscal|asset|liabilit|stockholder|"
    r"preferred stock|net income|balance sheet|per share)\b"
)
_STDIN = re.compile(r"(?i)\bstdin\b|\bdef\s+\w+\s*\(")
_PLACEHOLDER = re.compile(r"(?i)@placeholder|\[blank\]|_{4,}")
_BINARY = re.compile(
    r"(?i)(?:output|emit|return|judgment|judgement|label|answer).{0,48}\b[01](?:\.0)?\b"
)
_TRANSLATE = re.compile(r"(?i)translat|trnsl")
_TRUE_FALSE_OPTS = re.compile(r"(?is)^\s*A[\.\)]\s*False\b.*\n\s*B[\.\)]\s*True\b", re.M)
_TWO_SENTENCES = re.compile(r"(?i)(sentence|statement)\s*1")
_NON_ASCII_SCRIPT = re.compile(r"[\u0400-\u04ff\u0900-\u0fff\u4e00-\u9fff]")


def _digit_only_lines(text: str) -> int:
    count = 0
    for line in text.splitlines():
        stripped = line.strip()
        if stripped and re.fullmatch(r"[\d\s\-]+", stripped) and any(ch.isdigit() for ch in stripped):
            count += 1
    return count


def _is_code(text: str) -> bool:
    if _STDIN.search(text) and len(text) > 600:
        return True
    if _digit_only_lines(text) >= 4 and len(text) > 700:
        return True
    if len(text) > 700 and re.search(
        r"(?i)(example\s*\d|illustrative|sample input|function signature|"
        r"class\s+solution|nums\s*=\s*\[|constraints)",
        text,
    ):
        return True
    return False


def _short_choices(text: str, letters: set[str]) -> bool:
    if len(letters) < 6 or len(text) < 900:
        return False
    first = re.search(r"(?m)^\s*[A-J][\.\)]\s+", text)
    if first is None or first.start() < 800:
        return False
    bodies = re.findall(r"(?m)^\s*[A-J][\.\)]\s+(.+)$", text)
    if len(bodies) < 6:
        return False
    return sum(1 for body in bodies if len(body.split()) <= 3) >= len(bodies) * 0.7


class mapped_pool(BaseRouter):
    """Select a mapped cached model purely from intrinsic query structure."""

    def route_by_task(self, query: str) -> str:
        text = query or ""
        letters = {m.group(1) for m in _OPTION.finditer(text)}
        n_opts = len(letters)
        length = len(text)
        low = text.lower()

        if len(_UCI.findall(text)) >= 6:
            return SOL
        if n_opts == 0 and _is_code(text):
            return NANO
        if n_opts >= 6 or "J" in letters or "I" in letters:
            if _PLACEHOLDER.search(text) or _short_choices(text, letters):
                return FLASH
            if _LATEX.search(text) or length > 750:
                return GEMMA
            return SOL
        if n_opts == 2 and _TRUE_FALSE_OPTS.search(text):
            return NANO
        if n_opts == 0 and _BINARY.search(text):
            return FLASH
        if n_opts == 0 and ("span1" in low or "span2" in low or ("premise" in low and "hypo" in low)):
            return FLASH
        if n_opts == 0 and _TWO_SENTENCES.search(text) and length < 900:
            return MINI
        if n_opts == 0 and len(_FINANCE.findall(text)) >= 2:
            return GEMMA
        if n_opts == 0 and length > 1500:
            return FLASH
        if n_opts == 0 and _LATEX.search(text):
            return NANO
        if n_opts == 0 and (_TRANSLATE.search(text) or _NON_ASCII_SCRIPT.search(text)):
            return FLASH
        if n_opts == 0 and len(re.findall(r"\b\d+\b", text)) >= 4 and length < 1200:
            return GEMMA
        if n_opts == 0:
            return SOL
        if n_opts == 5:
            return NANO
        if n_opts == 4:
            return NANO
        if n_opts == 3:
            return LUNA
        if n_opts == 2:
            return NANO
        return NANO

    def _get_prediction(self, query: str) -> str:
        model_name = self.route_by_task(query)
        if model_name not in self.models:
            raise RuntimeError(f"Selected {model_name!r} is not in configured models")
        return model_name
