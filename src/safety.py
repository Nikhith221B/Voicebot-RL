"""Safety layer and human control: constraints, masking, freezing, rollback.

Human control is *implemented*, not just described. The learned policy proposes; the
safety layer disposes. Constraints come from ``configs/safety_rules.yaml`` so a human
can edit guardrails without retraining, and every policy version is reversible.

Public API:
    * ``apply_safety_constraints(state, candidate_actions, config)``
        Enforce: if customer said stop -> only STOP_CONTACT / POLITE_CLOSE; if not
        interested -> block PITCH_PROJECT / ASK_BUDGET / ASK_TIMELINE; if busy or
        callback requested -> block aggressive selling actions; if under-qualified ->
        block ESCALATE_TO_HUMAN; if a slot is known -> block re-asking it;
        if an action is globally frozen -> block it.
    * ``SafePolicyWrapper``
        Wraps any policy and returns only safety-approved actions, recording what was
        blocked and why.
    * ``RollbackManager``
        Versioned policies under ``runs/.../policies/policy_v###.json`` with an
        ``active_policy.json`` pointer; rollback restores a previous version.

Outputs:
    * ``rollback_manifest.json`` and supporting blocked-action records.

Design rule:
    Graceful failure — if the learner is unavailable, the system must fall back to the
    last good policy. Learning failure must never cause call failure.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from src.action_space import SLOT_ASK_ACTIONS, DialogueAction
from src.behavior_policy import Policy, StateFeatures


@dataclass(frozen=True)
class SafetyConfig:
    """Human-authored action constraints loaded from ``configs/safety_rules.yaml``."""

    rules: dict[str, Any]

    @classmethod
    def from_path(cls, path: Path | str) -> "SafetyConfig":
        with Path(path).open("r", encoding="utf-8") as fh:
            return cls(yaml.safe_load(fh) or {})

    @property
    def frozen_actions(self) -> set[DialogueAction]:
        return {
            DialogueAction(a)
            for a in self.rules.get("frozen_actions", [])
            if a in DialogueAction.__members__
        }


@dataclass(frozen=True)
class BlockedAction:
    """One blocked recommendation with a machine-readable reason."""

    action: DialogueAction
    reason: str


@dataclass(frozen=True)
class SafetyResult:
    """Output of applying safety constraints to a candidate action list."""

    allowed_actions: list[DialogueAction]
    blocked_actions: list[BlockedAction] = field(default_factory=list)


def load_safety_config(path: Path | str) -> SafetyConfig:
    """Load safety rules from YAML."""
    return SafetyConfig.from_path(path)


def _state_value(state: StateFeatures | Any, key: str, default: Any = False) -> Any:
    """Read a state field from either a flat feature dict or a DialogueState object."""
    if isinstance(state, dict):
        return state.get(key, default)
    return getattr(state, key, default)


def _truthy_state(state: StateFeatures | Any, key: str) -> bool:
    return bool(_state_value(state, key, False))


def _customer_busy_or_callback(state: StateFeatures | Any) -> bool:
    return _truthy_state(state, "customer_said_busy") or _truthy_state(
        state, "customer_requested_callback"
    )


def _num_slots_filled(state: StateFeatures | Any) -> int:
    value = _state_value(state, "num_slots_filled", None)
    if value is not None:
        return int(value)
    return sum(
        int(_truthy_state(state, key))
        for key in ("has_property_type", "has_location", "has_budget", "has_timeline")
    )


def _rule_actions(config: SafetyConfig, rule_name: str, action_key: str) -> set[DialogueAction]:
    raw = config.rules.get(rule_name, {}).get(action_key, [])
    return {DialogueAction(a) for a in raw if a in DialogueAction.__members__}


def _block(action: DialogueAction, reason: str, blocked: list[BlockedAction]) -> bool:
    blocked.append(BlockedAction(action=action, reason=reason))
    return True


def apply_safety_constraints(
    state: StateFeatures | Any,
    candidate_actions: list[DialogueAction],
    config: SafetyConfig,
) -> SafetyResult:
    """Filter candidate actions through human-authored safety constraints.

    Constraints are hard masks. If all candidates are blocked, the function falls back
    to ``STOP_CONTACT`` for stop-contact states, otherwise ``POLITE_CLOSE`` if it is not
    frozen. This gives graceful failure: the wrapper can always return a safe action.
    """
    blocked: list[BlockedAction] = []
    frozen = config.frozen_actions
    allowed_only: set[DialogueAction] | None = None

    if _truthy_state(state, "customer_said_stop"):
        allowed_only = _rule_actions(config, "if_customer_said_stop", "allowed_actions")

    not_interested_blocked = _rule_actions(config, "if_customer_not_interested", "blocked_actions")
    busy_callback_blocked = _rule_actions(
        config, "if_customer_busy_or_callback", "blocked_actions"
    )
    underqualified_blocked = _rule_actions(
        config, "if_missing_minimum_qualification", "blocked_actions"
    )
    min_slots_for_escalation = 2

    allowed: list[DialogueAction] = []
    for action in candidate_actions:
        if action in frozen and _block(action, "globally_frozen", blocked):
            continue
        if allowed_only is not None and action not in allowed_only and _block(
            action, "customer_said_stop_allowed_actions_only", blocked
        ):
            continue
        if (
            _truthy_state(state, "customer_not_interested")
            and action in not_interested_blocked
            and _block(action, "customer_not_interested_blocks_selling", blocked)
        ):
            continue
        if (
            _customer_busy_or_callback(state)
            and action in busy_callback_blocked
            and _block(action, "customer_busy_or_callback_blocks_selling", blocked)
        ):
            continue
        if (
            _num_slots_filled(state) < min_slots_for_escalation
            and action in underqualified_blocked
            and _block(action, "missing_minimum_qualification_blocks_escalation", blocked)
        ):
            continue
        slot = SLOT_ASK_ACTIONS.get(action)
        if slot and bool(config.rules.get("if_slot_already_known", {}).get("block_redundant_slot_questions", True)):
            if _truthy_state(state, f"has_{slot}") and _block(
                action, f"slot_already_known:{slot}", blocked
            ):
                continue
        allowed.append(action)

    if not allowed:
        if _customer_busy_or_callback(state):
            for fallback in (
                DialogueAction.SCHEDULE_CALLBACK,
                DialogueAction.POLITE_CLOSE,
                DialogueAction.FOLLOWUP_CONTEXT,
            ):
                if fallback not in frozen:
                    allowed = [fallback]
                    break
        elif _truthy_state(state, "customer_said_stop"):
            allowed = [DialogueAction.STOP_CONTACT]
        else:
            allowed = [DialogueAction.POLITE_CLOSE]
        if allowed and allowed[0] in frozen:
            allowed = [DialogueAction.POLITE_CLOSE]
    return SafetyResult(allowed_actions=allowed, blocked_actions=blocked)


class SafePolicyWrapper(Policy):
    """Wrap a policy and return only safety-approved actions."""

    name = "safe_policy_wrapper"

    def __init__(
        self,
        base_policy: Policy,
        config: SafetyConfig,
        *,
        action_vocabulary: list[DialogueAction] | None = None,
        top_k: int = 5,
    ) -> None:
        self.base_policy = base_policy
        self.config = config
        self.action_vocabulary = action_vocabulary or list(DialogueAction)
        self.top_k = top_k
        self.blocked_records: list[dict[str, Any]] = []

    def fit(self, transitions) -> "SafePolicyWrapper":
        return self

    def _candidate_actions(self, state_features: StateFeatures) -> list[DialogueAction]:
        top_k = getattr(self.base_policy, "predict_top_k", None)
        if callable(top_k):
            actions = [a for a, _ in top_k(state_features, k=self.top_k)]
        else:
            actions = [self.base_policy.predict_action(state_features)]
        # Add vocabulary as fallback candidates so safety can choose another supported
        # action when the top policy recommendation is blocked.
        for action in self.action_vocabulary:
            if action is not DialogueAction.UNKNOWN and action not in actions:
                actions.append(action)
        return actions

    def predict_action(self, state_features: StateFeatures) -> DialogueAction:
        candidates = self._candidate_actions(state_features)
        result = apply_safety_constraints(state_features, candidates, self.config)
        if result.blocked_actions:
            self.blocked_records.append(
                {
                    "stage": state_features.get("conversation_stage", "UNKNOWN"),
                    "recommended_action": candidates[0].value,
                    "safe_action": result.allowed_actions[0].value,
                    "blocked": [
                        {"action": b.action.value, "reason": b.reason}
                        for b in result.blocked_actions
                    ],
                }
            )
        return result.allowed_actions[0]

    def predict_actions(self, state_dicts: list[StateFeatures]) -> list[DialogueAction]:
        return [self.predict_action(s) for s in state_dicts]

    def predict_proba(self, state_features: StateFeatures) -> dict[str, float]:
        return {self.predict_action(state_features).value: 1.0}


class RollbackManager:
    """Version policy JSON files and maintain an active-policy pointer."""

    def __init__(self, run_dir: Path | str) -> None:
        self.run_dir = Path(run_dir)
        self.policy_dir = self.run_dir / "policies"
        self.policy_dir.mkdir(parents=True, exist_ok=True)
        self.active_policy_path = self.run_dir / "active_policy.json"
        self.manifest_path = self.run_dir / "rollback_manifest.json"

    def save_policy_version(self, policy_doc: dict[str, Any]) -> dict[str, Any]:
        version = int(policy_doc.get("version", 1))
        version_path = self.policy_dir / f"policy_v{version:03d}.json"
        with version_path.open("w", encoding="utf-8") as fh:
            json.dump(policy_doc, fh, indent=2, ensure_ascii=False)
        shutil.copyfile(version_path, self.active_policy_path)
        existing = self._read_manifest()
        versions = {
            int(v["version"]): v
            for v in existing.get("available_versions", [])
            if "version" in v and "path" in v
        }
        versions[version] = {"version": version, "path": str(version_path)}
        manifest = {
            "active_version": version,
            "active_policy": str(self.active_policy_path),
            "available_versions": [versions[v] for v in sorted(versions)],
            "rollback_command": "RollbackManager(...).rollback_to_version(<version>)",
        }
        self._write_manifest(manifest)
        return manifest

    def rollback_to_version(self, version: int) -> dict[str, Any]:
        version_path = self.policy_dir / f"policy_v{version:03d}.json"
        if not version_path.exists():
            raise FileNotFoundError(f"No policy version found: {version_path}")
        shutil.copyfile(version_path, self.active_policy_path)
        manifest = self._read_manifest()
        manifest["active_version"] = version
        manifest["active_policy"] = str(self.active_policy_path)
        self._write_manifest(manifest)
        return manifest

    def _read_manifest(self) -> dict[str, Any]:
        if not self.manifest_path.exists():
            return {"available_versions": []}
        with self.manifest_path.open("r", encoding="utf-8") as fh:
            return json.load(fh)

    def _write_manifest(self, manifest: dict[str, Any]) -> None:
        with self.manifest_path.open("w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=2, ensure_ascii=False)
