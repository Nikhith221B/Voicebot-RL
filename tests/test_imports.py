"""Smoke test: every module in the package imports cleanly.

Ensures every package module imports cleanly so components stay independently testable.
"""

from __future__ import annotations

import importlib

import pytest

MODULES = [
    "src",
    "src.schemas",
    "src.parser",
    "src.text_utils",
    "src.action_space",
    "src.action_mapper",
    "src.state_builder",
    "src.reward",
    "src.transitions",
    "src.behavior_policy",
    "src.offline_rl",
    "src.evaluation",
    "src.io_utils",
    "src.reporting",
    "src.safety",
    "src.conservative_policy",
    "src.inspect_policy",
    "src.train",
]


@pytest.mark.parametrize("module_name", MODULES)
def test_module_imports(module_name: str) -> None:
    assert importlib.import_module(module_name) is not None
