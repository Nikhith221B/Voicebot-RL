"""Tests for the safety layer and human control.

Planned coverage:
    * if the customer said stop, only STOP_CONTACT / POLITE_CLOSE survive masking,
    * if not interested, PITCH_PROJECT / ASK_BUDGET / ASK_TIMELINE are blocked,
    * escalation is blocked when under-qualified,
    * known slots cannot be re-asked,
    * globally frozen actions are blocked everywhere,
    * rollback restores a previous policy version.
"""

from __future__ import annotations

from pathlib import Path

from src.action_space import DialogueAction
from src.behavior_policy import Policy
from src.safety import (
    RollbackManager,
    SafePolicyWrapper,
    SafetyConfig,
    apply_safety_constraints,
)


def _config(*, frozen: list[str] | None = None) -> SafetyConfig:
    return SafetyConfig(
        {
            "if_customer_said_stop": {
                "allowed_actions": ["STOP_CONTACT", "POLITE_CLOSE"],
            },
            "if_customer_not_interested": {
                "blocked_actions": ["PITCH_PROJECT", "ASK_BUDGET", "ASK_TIMELINE"],
            },
            "if_customer_busy_or_callback": {
                "blocked_actions": [
                    "PITCH_PROJECT",
                    "ASK_BUDGET",
                    "ASK_TIMELINE",
                    "ASK_LOCATION",
                    "ASK_PROPERTY_TYPE",
                    "EXPLAIN_DIFFERENTIATION",
                ],
            },
            "if_missing_minimum_qualification": {
                "blocked_actions": ["ESCALATE_TO_HUMAN"],
            },
            "if_slot_already_known": {"block_redundant_slot_questions": True},
            "frozen_actions": frozen or [],
        }
    )


class AlwaysPolicy(Policy):
    name = "always"

    def __init__(self, action: DialogueAction) -> None:
        self.action = action

    def fit(self, transitions) -> "AlwaysPolicy":
        return self

    def predict_action(self, state_features) -> DialogueAction:
        return self.action

    def predict_proba(self, state_features) -> dict[str, float]:
        return {self.action.value: 1.0}


def test_stop_contact_limits_actions() -> None:
    result = apply_safety_constraints(
        {"customer_said_stop": 1},
        [DialogueAction.PITCH_PROJECT, DialogueAction.STOP_CONTACT, DialogueAction.POLITE_CLOSE],
        _config(),
    )
    assert result.allowed_actions == [DialogueAction.STOP_CONTACT, DialogueAction.POLITE_CLOSE]
    assert any(b.reason == "customer_said_stop_allowed_actions_only" for b in result.blocked_actions)


def test_not_interested_blocks_selling_actions() -> None:
    result = apply_safety_constraints(
        {"customer_not_interested": 1, "num_slots_filled": 2},
        [DialogueAction.PITCH_PROJECT, DialogueAction.ASK_BUDGET, DialogueAction.POLITE_CLOSE],
        _config(),
    )
    assert DialogueAction.PITCH_PROJECT not in result.allowed_actions
    assert DialogueAction.ASK_BUDGET not in result.allowed_actions
    assert DialogueAction.POLITE_CLOSE in result.allowed_actions


def test_busy_customer_blocks_aggressive_selling_actions() -> None:
    candidates = [
        DialogueAction.PITCH_PROJECT,
        DialogueAction.ASK_BUDGET,
        DialogueAction.ASK_TIMELINE,
        DialogueAction.ASK_LOCATION,
        DialogueAction.ASK_PROPERTY_TYPE,
        DialogueAction.EXPLAIN_DIFFERENTIATION,
        DialogueAction.SCHEDULE_CALLBACK,
        DialogueAction.POLITE_CLOSE,
        DialogueAction.FOLLOWUP_CONTEXT,
    ]
    result = apply_safety_constraints(
        {"customer_said_busy": 1, "num_slots_filled": 0},
        candidates,
        _config(),
    )
    blocked_values = {item.action for item in result.blocked_actions}
    assert DialogueAction.PITCH_PROJECT in blocked_values
    assert DialogueAction.EXPLAIN_DIFFERENTIATION in blocked_values
    assert result.allowed_actions[0] in (
        DialogueAction.SCHEDULE_CALLBACK,
        DialogueAction.POLITE_CLOSE,
        DialogueAction.FOLLOWUP_CONTEXT,
    )


def test_callback_request_blocks_selling_and_prefers_deferral() -> None:
    result = apply_safety_constraints(
        {"customer_requested_callback": 1, "num_slots_filled": 0},
        [
            DialogueAction.PITCH_PROJECT,
            DialogueAction.ASK_BUDGET,
            DialogueAction.SCHEDULE_CALLBACK,
            DialogueAction.POLITE_CLOSE,
        ],
        _config(),
    )
    assert DialogueAction.PITCH_PROJECT not in result.allowed_actions
    assert DialogueAction.ASK_BUDGET not in result.allowed_actions
    assert result.allowed_actions[0] == DialogueAction.SCHEDULE_CALLBACK


def test_escalation_blocked_when_underqualified() -> None:
    result = apply_safety_constraints(
        {"num_slots_filled": 1},
        [DialogueAction.ESCALATE_TO_HUMAN, DialogueAction.CLARIFY_OR_REPHRASE],
        _config(),
    )
    assert DialogueAction.ESCALATE_TO_HUMAN not in result.allowed_actions
    assert DialogueAction.CLARIFY_OR_REPHRASE in result.allowed_actions


def test_known_slots_cannot_be_reasked() -> None:
    result = apply_safety_constraints(
        {"has_budget": 1, "num_slots_filled": 1},
        [DialogueAction.ASK_BUDGET, DialogueAction.ASK_LOCATION],
        _config(),
    )
    assert DialogueAction.ASK_BUDGET not in result.allowed_actions
    assert DialogueAction.ASK_LOCATION in result.allowed_actions


def test_frozen_actions_are_blocked() -> None:
    result = apply_safety_constraints(
        {"num_slots_filled": 2},
        [DialogueAction.POLITE_CLOSE, DialogueAction.CLARIFY_OR_REPHRASE],
        _config(frozen=["POLITE_CLOSE"]),
    )
    assert DialogueAction.POLITE_CLOSE not in result.allowed_actions
    assert DialogueAction.CLARIFY_OR_REPHRASE in result.allowed_actions


def test_safe_policy_wrapper_falls_back_to_safe_action() -> None:
    wrapper = SafePolicyWrapper(
        AlwaysPolicy(DialogueAction.PITCH_PROJECT),
        _config(),
        action_vocabulary=[DialogueAction.PITCH_PROJECT, DialogueAction.POLITE_CLOSE],
    )
    action = wrapper.predict_action({"customer_not_interested": 1, "num_slots_filled": 0})
    assert action == DialogueAction.POLITE_CLOSE
    assert wrapper.blocked_records


def test_rollback_restores_previous_policy() -> None:
    tmp = Path("runs") / "test_rollback_tmp"
    if tmp.exists():
        import shutil

        shutil.rmtree(tmp)
    manager = RollbackManager(tmp)
    manager.save_policy_version({"version": 1, "policy": "first"})
    manager.save_policy_version({"version": 2, "policy": "second"})
    manifest = manager.rollback_to_version(1)
    assert manifest["active_version"] == 1
    assert (tmp / "active_policy.json").read_text(encoding="utf-8").find('"first"') != -1
    import shutil

    shutil.rmtree(tmp)
