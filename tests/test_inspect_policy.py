"""Tests for concrete transcript examples in policy inspection."""

from __future__ import annotations

from pathlib import Path

from src.action_space import DialogueAction
from src.behavior_policy import MostCommonActionByStagePolicy
from src.conservative_policy import ConservativeDeployablePolicy
from src.inspect_policy import (
    _is_aggressive_selling_action,
    collect_policy_examples,
    format_concrete_examples_section,
    generate_policy_inspection,
    repeated_question_explanation,
    transcript_context_before_turn,
)
from tests.conftest import lightweight_fqi
from src.parser import parse_transcript_text
from src.reward import get_default_reward_config
from src.safety import SafePolicyWrapper, load_safety_config
from src.schemas import Call, Speaker, Turn
from src.transitions import build_transitions


def _busy_call() -> Call:
    return parse_transcript_text(
        "\n".join(
            [
                "[2026-05-25 11:56:00 UTC]  AI ASSISTANT : Hello, is this a good time?",
                "[2026-05-25 11:56:02 UTC]  CUSTOMER    : I am busy, call me later.",
                "[2026-05-25 11:56:05 UTC]  AI ASSISTANT : Let me quickly tell you about the project.",
            ]
        ),
        call_id="busy_call",
    )


def _stop_contact_call() -> Call:
    return Call(
        call_id="stop_call",
        turns=[
            Turn(index=0, speaker=Speaker.BOT, text="Hello there."),
            Turn(index=1, speaker=Speaker.CUSTOMER, text="Please stop calling me."),
            Turn(index=2, speaker=Speaker.BOT, text="Sure, have a nice day."),
        ],
    )


def test_transcript_context_uses_actual_turn_text() -> None:
    call = _busy_call()
    context = transcript_context_before_turn(call, bot_turn_index=2)
    assert len(context) <= 4
    assert any("busy" in line.lower() for line in context)


def test_repeated_question_explanation_without_known_slot() -> None:
    text = repeated_question_explanation({"num_slots_filled": 0})
    assert "low-progress loop" in text
    assert "already answered" not in text.lower()
    assert "already provided" not in text.lower()


def test_repeated_question_explanation_with_known_slot() -> None:
    text = repeated_question_explanation({"has_budget": 1, "num_slots_filled": 1})
    assert "already provided" in text.lower()
    assert "low-progress loop" not in text


def test_collect_policy_examples_finds_busy_and_stop_categories() -> None:
    calls = [_busy_call(), _stop_contact_call()]
    transitions = build_transitions(calls, config=get_default_reward_config())
    baseline = MostCommonActionByStagePolicy().fit(transitions)
    learned = lightweight_fqi().fit(transitions)
    deployable = ConservativeDeployablePolicy(
        baseline,
        learned,
        load_safety_config("configs/safety_rules.yaml"),
        transitions,
        min_stage_action_support=1,
        min_q_advantage=-999.0,
    )
    deployable.build_decisions(transitions)
    safe_policy = SafePolicyWrapper(
        learned,
        load_safety_config("configs/safety_rules.yaml"),
        action_vocabulary=[DialogueAction(a) for a in learned.actions_],
    )

    examples, _notes = collect_policy_examples(
        calls,
        transitions,
        baseline,
        learned,
        deployable,
        safe_policy,
        max_examples=8,
    )
    categories = {example.category for example in examples}
    assert "customer_busy_or_callback" in categories
    assert "customer_stop_contact" in categories
    assert all(example.context_lines for example in examples)
    busy_example = next(
        example for example in examples if example.category == "customer_busy_or_callback"
    )
    if _is_aggressive_selling_action(busy_example.deployable_action):
        assert busy_example.title.startswith("Failure mode")
    else:
        assert busy_example.title == "Busy or call later"


def test_format_concrete_examples_section_renders_markdown() -> None:
    from src.inspect_policy import PolicyExample

    section = format_concrete_examples_section(
        [
            PolicyExample(
                category="customer_busy_or_callback",
                title="Busy or call later",
                call_id="busy_call",
                turn_index=2,
                context_lines=('Customer: "I am busy, call me later."',),
                historical_action="PITCH_PROJECT",
                baseline_action="PITCH_PROJECT",
                learned_action="SCHEDULE_CALLBACK",
                deployable_action="SCHEDULE_CALLBACK",
                safe_action="SCHEDULE_CALLBACK",
                safety_result="Allowed `SCHEDULE_CALLBACK`.",
                explanation="The learned policy respects availability instead of continuing the pitch.",
            )
        ],
        [],
    )
    text = "\n".join(section)
    assert "## Concrete Policy Examples" in text
    assert "I am busy, call me later." in text
    assert "Why it matters:" in text


def test_generate_policy_inspection_includes_concrete_examples(tmp_path: Path) -> None:
    calls = [_busy_call()]
    transitions = build_transitions(calls, config=get_default_reward_config())
    baseline = MostCommonActionByStagePolicy().fit(transitions)
    learned = lightweight_fqi().fit(transitions)
    safe_policy = SafePolicyWrapper(
        learned,
        load_safety_config("configs/safety_rules.yaml"),
        action_vocabulary=[DialogueAction(a) for a in learned.actions_],
    )
    report_path = tmp_path / "policy_inspection.md"
    blocked_path = tmp_path / "blocked_actions_report.csv"

    generate_policy_inspection(
        calls,
        transitions,
        baseline,
        learned,
        safe_policy,
        report_path=report_path,
        blocked_actions_path=blocked_path,
    )

    report = report_path.read_text(encoding="utf-8")
    assert "## Concrete Policy Examples" in report
    assert "busy_call" in report
