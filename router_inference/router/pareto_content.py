# SPDX-FileCopyrightText: Copyright contributors to the RouterArena project
# SPDX-License-Identifier: Apache-2.0

"""Choose a model from the structure and semantics of the request."""

import re

from router_inference.router.base_router import BaseRouter

LUNA = "openai/gpt-6-luna"
HAIKU = "anthropic/claude-haiku-5.5"
TERRA = "openai/gpt-6.1-terra"
SOL = "openai/gpt-6.2-sol"

_CHOICE = re.compile(r"(?m)^[ \t]*([A-Z])[.)][ \t]+\S")
_MOVE = re.compile(r"\b[a-h][1-8][a-h][1-8][qrbn]?\b")
_CODE = re.compile(
    r"```(?:python|cpp|java|javascript)?[ \t]*\n|"
    r"\b(?:def|function)\s+\w+\s*\(|\bclass\s+\w+\s*[:{]",
    re.IGNORECASE,
)
_INPUT = re.compile(r"\b(?:input|stdin)\b", re.IGNORECASE)
_OUTPUT = re.compile(r"\b(?:output|stdout)\b", re.IGNORECASE)
_MATH = re.compile(
    r"\\(?:frac|sqrt|sum|prod|int|binom|log|pmod)\b|"
    r"\b(?:polynomial|modulo|eigenvalue|derivative|integral)\b|"
    r"\b\d+(?:\.\d+)?\s*[+×÷=]\s*\d+",
    re.IGNORECASE,
)


class ParetoContentRouter(BaseRouter):
    """Use specialist models for code, formal reasoning and short open questions."""

    def _get_prediction(self, query: str) -> str:
        choices = set(_CHOICE.findall(query))
        has_choices = {"A", "B"} <= choices

        if len(set(_MOVE.findall(query))) >= 3:
            return TERRA
        if not has_choices and (
            _CODE.search(query) or (_INPUT.search(query) and _OUTPUT.search(query))
        ):
            return HAIKU
        if _MATH.search(query):
            return TERRA
        if has_choices or len(query.split()) > 200:
            return LUNA
        return SOL
