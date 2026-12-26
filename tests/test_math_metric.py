# SPDX-FileCopyrightText: Copyright contributors to the RouterArena project
# SPDX-License-Identifier: Apache-2.0

"""Tests for boxed maths answers (math_metric in llm_evaluation/metrics.py)."""

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "llm_evaluation"))

from metrics import math_metric, strip_answer_wrapper  # noqa: E402


def score(boxed, reference):
    return math_metric(f"So the answer is \\boxed{{{boxed}}}.", reference)[0]


@pytest.mark.parametrize(
    "boxed, reference",
    [
        (r"{40\%}", "40%"),
        ("{16959131390.10}", "16959131390.1"),
        ("{73}", "073"),
        ("{32,000}", "32000"),
        ("{4.30}", "4.3"),
        (r"{{ 62\% }}", "62%"),
        (r"\text{yes}", "yes"),
        (r"{\text{Yes}}", "yes"),
        (r"\text{Harry}", "Harry"),
        ("{(2, 4)}", "(2,4)"),
        # The reference can carry the wrapper too
        ("even", r"\text{even}"),
        ("C", r"\text{(C)}"),
    ],
)
def test_wrapped_right_answer_scores_one(boxed, reference):
    assert score(boxed, reference) == 1.0


@pytest.mark.parametrize(
    "plain, wrapped",
    [("40%", r"{40\%}"), ("yes", r"\text{yes}"), ("4.3", "{4.30}")],
)
def test_wrapper_does_not_matter_on_either_side(plain, wrapped):
    assert score(wrapped, plain) == 1.0
    assert score(plain, wrapped) == 1.0
    assert score(wrapped, wrapped) == 1.0


@pytest.mark.parametrize(
    "boxed, reference",
    [
        (r"{41\%}", "40%"),
        (r"{-3.8\%}", "3.8%"),
        (r"{2.57\%}", "2.6%"),
        (r"\text{no}", "yes"),
        ("odd", r"\text{even}"),
        ("D", r"\text{(C)}"),
        # Units and words stay part of the answer
        (r"\text{40 thousand}", "40"),
        # Two answers are not one number
        ("{2,3}", "23"),
        ("{0,500}", "500"),
        (r"\text{2,3}", "23"),
        ("{(4, 2)}", "(2,4)"),
        (r"{a = 40\%, b = 62\%}", "62%"),
        ("{}", "0"),
        (r"\text{}", "0"),
    ],
)
def test_wrong_answer_in_a_wrapper_still_scores_zero(boxed, reference):
    assert score(boxed, reference) == 0.0


@pytest.mark.parametrize(
    "boxed, reference",
    [
        ("42", "42"),
        (r"40\%", "40%"),
        (r"\frac{1}{2}", r"\frac{1}{2}"),
        (r"{\frac{1}{2}}", r"\frac{1}{2}"),
        (r"{32 + 29 = 61}", "61"),
        (r"{y = -2x}", "y = -2x"),
        (r"\text{even}", r"\text{even}"),
    ],
)
def test_answers_that_already_passed_still_pass(boxed, reference):
    assert score(boxed, reference) == 1.0


@pytest.mark.parametrize(
    "answer",
    [
        r"\frac{1}{2}",
        "{1}{2}",
        r"\text{a} + \text{b}",
        r"\{1, 2\}",
        r"{40\}",
        "{40",
        "40}",
        "{2,3}",
        "{}",
        "{ }",
        r"\text{}",
        "",
    ],
)
def test_only_a_wrapper_around_the_whole_answer_is_removed(answer):
    assert strip_answer_wrapper(answer) == answer


def test_escaped_braces_inside_a_wrapper_are_kept():
    assert strip_answer_wrapper(r"{\{1, 2\}}") == r"\{1, 2\}"
