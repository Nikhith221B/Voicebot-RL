"""Policy inspection: make the learned policy auditable by a human.

Produces a human-readable report so a reviewer who does not yet trust the policy can
see exactly where and how it differs from the current bot, and what the safety layer
blocked.

Public API:
    * generate a ``policy_inspection.md`` covering:
        - top recommended action per conversation stage,
        - the top changed decisions vs the baseline (where and how it disagrees),
        - unsafe recommendations that the safety layer blocked,
        - concrete examples showing state -> historical action -> learned action ->
          safe action.

Outputs:
    * ``policy_inspection.md``, ``blocked_actions_report.csv``.

Design rule:
    Inspectability is a first-class requirement, not a nicety — a policy you cannot
    read is a policy you cannot safely deploy.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.action_space import DialogueAction
from src.behavior_policy import Policy
from src.conservative_policy import DEPLOYMENT_NOTE, ConservativeDeployablePolicy
from src.evaluation import predict_actions
from src.safety import SafePolicyWrapper, apply_safety_constraints
from src.schemas import Call, Speaker, Transition

_BUSY_AGGRESSIVE_ACTIONS = frozenset(
    {
        DialogueAction.PITCH_PROJECT.value,
        DialogueAction.ASK_BUDGET.value,
        DialogueAction.ASK_TIMELINE.value,
        DialogueAction.ASK_LOCATION.value,
        DialogueAction.ASK_PROPERTY_TYPE.value,
        DialogueAction.EXPLAIN_DIFFERENTIATION.value,
    }
)


def _is_aggressive_selling_action(action: str) -> bool:
    return action in _BUSY_AGGRESSIVE_ACTIONS


def repeated_question_explanation(state: dict) -> str:
    """Explain repeated-question examples without over-claiming customer answers."""
    slot_known = int(state.get("num_slots_filled", 0) or 0) > 0 or any(
        bool(state.get(f"has_{slot}"))
        for slot in ("property_type", "location", "budget", "timeline")
    )
    if slot_known:
        return (
            "The historical bot repeated a slot question after the customer had already "
            "provided that information; clarification is a safer alternative than "
            "continuing the same slot-collection pattern."
        )
    return (
        "The historical bot appears to stay in a low-progress loop; the learned/"
        "safety policy treats clarification as a safer alternative than continuing "
        "the same slot-collection pattern."
    )


@dataclass(frozen=True)
class PolicyExample:
    """One concrete transcript-backed policy comparison for human review."""

    category: str
    title: str
    call_id: str
    turn_index: int
    context_lines: tuple[str, ...]
    historical_action: str
    baseline_action: str
    learned_action: str
    deployable_action: str
    safe_action: str
    safety_result: str
    explanation: str


def _speaker_label(speaker: Speaker) -> str:
    if speaker is Speaker.CUSTOMER:
        return "Customer"
    if speaker is Speaker.BOT:
        return "Bot"
    return "Unknown"


def transcript_context_before_turn(
    call: Call,
    bot_turn_index: int,
    *,
    max_lines: int = 4,
) -> tuple[str, ...]:
    """Return up to ``max_lines`` transcript utterances before a bot decision."""
    lines: list[str] = []
    for turn in call.turns[:bot_turn_index][-max_lines:]:
        text = turn.text.strip()
        if not text:
            continue
        lines.append(f'{_speaker_label(turn.speaker)}: "{text}"')
    return tuple(lines)


def _safety_result_text(
    learned_action: DialogueAction,
    safe_action: DialogueAction,
    blocked_actions: list,
) -> str:
    if not blocked_actions:
        return f"Allowed `{learned_action.value}`."
    blocked = next(
        (item for item in blocked_actions if item.action == learned_action),
        blocked_actions[0],
    )
    if blocked.action == learned_action:
        return (
            f"Blocked `{blocked.action.value}` ({blocked.reason}); "
            f"safe action `{safe_action.value}`."
        )
    return (
        f"Blocked candidate `{blocked.action.value}` ({blocked.reason}); "
        f"safe action `{safe_action.value}`."
    )


def _example_from_transition(
    *,
    category: str,
    title: str,
    explanation: str,
    transition: Transition,
    call: Call | None,
    baseline_action: DialogueAction,
    learned_action: DialogueAction,
    safe_action: DialogueAction,
    deployable_action: DialogueAction,
    safety_result: str,
) -> PolicyExample:
    context = (
        transcript_context_before_turn(call, transition.turn_index)
        if call is not None
        else ("Transcript unavailable for this call.",)
    )
    if not context:
        context = ("Call opening; no prior transcript context before this bot turn.",)
    return PolicyExample(
        category=category,
        title=title,
        call_id=transition.call_id,
        turn_index=transition.turn_index,
        context_lines=context,
        historical_action=transition.action.value,
        baseline_action=baseline_action.value,
        learned_action=learned_action.value,
        deployable_action=deployable_action.value,
        safe_action=safe_action.value,
        safety_result=safety_result,
        explanation=explanation,
    )


def collect_policy_examples(
    calls: list[Call],
    transitions: list[Transition],
    baseline_policy: Policy,
    learned_policy: Policy,
    deployable_policy: ConservativeDeployablePolicy | None,
    safety_layer: SafePolicyWrapper,
    *,
    max_examples: int = 8,
) -> tuple[list[PolicyExample], list[str]]:
    """Collect concrete transcript examples across the main review categories."""
    call_by_id = {call.call_id: call for call in calls}
    baseline_actions = predict_actions(baseline_policy, transitions)
    learned_actions = predict_actions(learned_policy, transitions)
    deployable_by_key: dict[tuple[str, int], DialogueAction] = {}
    record_by_key: dict[tuple[str, int], object] = {}
    if deployable_policy is not None and deployable_policy.decision_records:
        for record in deployable_policy.decision_records:
            key = (record.call_id, record.turn_index)
            deployable_by_key[key] = DialogueAction(record.deployable_action)
            record_by_key[key] = record

    vocabulary = [DialogueAction(a) for a in getattr(learned_policy, "actions_", [])]
    if not vocabulary:
        vocabulary = list(DialogueAction)

    category_titles = {
        "customer_busy_or_callback": "Busy or call later",
        "customer_not_interested": "Not interested",
        "customer_stop_contact": "Stop contact request",
        "bot_repeated_question": "Repeated question",
        "learned_differs_from_baseline": "Learned differs from baseline",
        "safety_blocks_learned": "Safety blocked learned action",
        "deployable_accepts_override": "Deployable accepted override",
        "deployable_rejects_override": "Deployable rejected override",
    }
    category_order = list(category_titles.keys())
    if deployable_policy is None:
        category_order = [
            key
            for key in category_order
            if not key.startswith("deployable_")
        ]

    examples_by_category: dict[str, PolicyExample] = {}
    notes: list[str] = []

    for transition, baseline_action, learned_action in zip(
        transitions, baseline_actions, learned_actions
    ):
        if len(examples_by_category) >= max_examples:
            break

        state = transition.state_features
        key = (transition.call_id, transition.turn_index)
        deployable_action = deployable_by_key.get(key, baseline_action)
        record = record_by_key.get(key)
        candidates = _candidate_actions(learned_policy, state, vocabulary)
        safety = apply_safety_constraints(state, candidates, safety_layer.config)
        safe_action = safety.allowed_actions[0]
        safety_text = _safety_result_text(
            learned_action, safe_action, safety.blocked_actions
        )
        call = call_by_id.get(transition.call_id)

        def add(category: str, explanation: str, *, title: str | None = None) -> None:
            if category in examples_by_category or category not in category_order:
                return
            examples_by_category[category] = _example_from_transition(
                category=category,
                title=title or category_titles[category],
                explanation=explanation,
                transition=transition,
                call=call,
                baseline_action=baseline_action,
                learned_action=learned_action,
                safe_action=safe_action,
                deployable_action=deployable_action,
                safety_result=safety_text,
            )

        if (
            "customer_busy_or_callback" not in examples_by_category
            and (
                bool(state.get("customer_said_busy"))
                or bool(state.get("customer_requested_callback"))
            )
        ):
            deployable_value = deployable_action.value
            still_selling = _is_aggressive_selling_action(deployable_value)
            if still_selling:
                add(
                    "customer_busy_or_callback",
                    "This is a failure-mode example: the customer signaled limited "
                    "availability, but the deployable or safety-wrapped action still "
                    "continues selling or explaining instead of deferring the call.",
                    title="Failure mode — Busy or call later",
                )
            else:
                add(
                    "customer_busy_or_callback",
                    "The customer signaled limited availability; deferring or scheduling "
                    "a callback is more appropriate than continuing the pitch.",
                )

        if (
            "customer_not_interested" not in examples_by_category
            and bool(state.get("customer_not_interested"))
        ):
            add(
                "customer_not_interested",
                "The customer rejected interest, so selling actions should give way to "
                "polite closure or other non-pushy moves.",
            )

        if (
            "customer_stop_contact" not in examples_by_category
            and bool(state.get("customer_said_stop"))
        ):
            add(
                "customer_stop_contact",
                "The customer asked to stop contact, so only winding-down actions are "
                "appropriate.",
            )

        repeated_questions = int(state.get("repeated_question_count", 0) or 0)
        if (
            "bot_repeated_question" not in examples_by_category
            and (
                repeated_questions > 0
                or transition.reward_components.get("repeated_same_question", 0.0) < 0
            )
        ):
            add(
                "bot_repeated_question",
                repeated_question_explanation(state),
            )

        if (
            "learned_differs_from_baseline" not in examples_by_category
            and learned_action != baseline_action
        ):
            add(
                "learned_differs_from_baseline",
                "The raw learned policy would choose a different dialogue act than the "
                "baseline in this state.",
            )

        learned_blocked = any(
            blocked.action == learned_action for blocked in safety.blocked_actions
        )
        if (
            "safety_blocks_learned" not in examples_by_category
            and (learned_blocked or (learned_action != safe_action and safety.blocked_actions))
        ):
            add(
                "safety_blocks_learned",
                "The safety layer rejected an unsafe learned recommendation and kept a "
                "human-approved alternative.",
            )

        if record is not None and getattr(record, "accepted_override", False):
            add(
                "deployable_accepts_override",
                "The deployable policy accepted a supported, high-advantage learned "
                "override instead of the baseline action.",
            )

        if (
            record is not None
            and record.learned_action != record.baseline_action
            and not record.accepted_override
        ):
            add(
                "deployable_rejects_override",
                "The deployable policy kept the baseline because support, Q-advantage, "
                "or safety constraints did not justify the learned override.",
            )

    examples = [examples_by_category[key] for key in category_order if key in examples_by_category]
    missing = [category_titles[key] for key in category_order if key not in examples_by_category]
    if missing:
        notes.append(
            "No matching transcript example was found for: "
            + ", ".join(missing)
            + "."
        )
    return examples[:max_examples], notes


def format_concrete_examples_section(
    examples: list[PolicyExample],
    notes: list[str],
) -> list[str]:
    """Render the concrete examples section for ``policy_inspection.md``."""
    lines = ["", "## Concrete Policy Examples", ""]
    if not examples:
        lines.append("No concrete transcript examples were found in the current run.")
        lines.extend("" if not notes else ["", *notes, ""])
        return lines

    for index, example in enumerate(examples, start=1):
        lines.extend(
            [
                f"### Example {index} — {example.title}",
                "",
                f"`{example.call_id}` turn `{example.turn_index}`",
                "",
                "Context:",
            ]
        )
        lines.extend(example.context_lines)
        lines.extend(
            [
                "",
                f"Historical action: `{example.historical_action}`",
                f"Baseline action: `{example.baseline_action}`",
                f"Raw learned action: `{example.learned_action}`",
                f"Deployable action: `{example.deployable_action}`",
                f"Safety-wrapped action: `{example.safe_action}`",
                f"Safety result: {example.safety_result}",
                "",
                "Why it matters:",
                example.explanation,
                "",
            ]
        )

    if notes:
        lines.extend(["Notes:", *notes, ""])
    return lines


def _top_actions_by_stage(actions: list[DialogueAction], transitions: list[Transition]) -> dict[str, str]:
    by_stage: dict[str, Counter[str]] = defaultdict(Counter)
    for action, t in zip(actions, transitions):
        stage = str(t.state_features.get("conversation_stage", "UNKNOWN"))
        by_stage[stage][action.value] += 1
    return {stage: counter.most_common(1)[0][0] for stage, counter in sorted(by_stage.items())}


def _candidate_actions(policy: Policy, state_features: dict, vocabulary: list[DialogueAction]) -> list[DialogueAction]:
    top_k = getattr(policy, "predict_top_k", None)
    if callable(top_k):
        actions = [a for a, _ in top_k(state_features, k=5)]
    else:
        actions = [policy.predict_action(state_features)]
    for action in vocabulary:
        if action is not DialogueAction.UNKNOWN and action not in actions:
            actions.append(action)
    return actions


def generate_policy_inspection(
    calls: list[Call],
    transitions: list[Transition],
    baseline_policy: Policy,
    learned_policy: Policy,
    safe_policy: SafePolicyWrapper,
    *,
    deployable_policy: ConservativeDeployablePolicy | None = None,
    report_path: Path,
    blocked_actions_path: Path,
    max_examples: int = 25,
) -> pd.DataFrame:
    """Generate ``policy_inspection.md`` and ``blocked_actions_report.csv``.

    The report focuses on what a reviewer needs before deployment: stage-level action
    tendencies, where the learned policy differs from the baseline, and exactly which
    unsafe recommendations were blocked by the safety layer.
    """
    baseline_actions = predict_actions(baseline_policy, transitions)
    learned_actions = predict_actions(learned_policy, transitions)
    deployable_actions = None
    if deployable_policy is not None and deployable_policy.decision_records:
        deployable_actions = [
            DialogueAction(record.deployable_action)
            for record in deployable_policy.decision_records
        ]
    elif deployable_policy is not None:
        deployable_actions = predict_actions(deployable_policy, transitions)
    vocabulary = [DialogueAction(a) for a in getattr(learned_policy, "actions_", [])]
    if not vocabulary:
        vocabulary = list(DialogueAction)

    blocked_rows: list[dict] = []
    changed_examples: list[dict] = []
    safe_actions: list[DialogueAction] = []
    top_recommendation_changed = 0

    for t, baseline_action, learned_action in zip(transitions, baseline_actions, learned_actions):
        candidates = _candidate_actions(learned_policy, t.state_features, vocabulary)
        result = apply_safety_constraints(t.state_features, candidates, safe_policy.config)
        safe_action = result.allowed_actions[0]
        safe_actions.append(safe_action)
        if learned_action != safe_action:
            top_recommendation_changed += 1

        if learned_action != baseline_action and len(changed_examples) < max_examples:
            changed_examples.append(
                {
                    "call_id": t.call_id,
                    "turn_index": t.turn_index,
                    "stage": t.state_features.get("conversation_stage", "UNKNOWN"),
                    "historical": t.action.value,
                    "baseline": baseline_action.value,
                    "learned": learned_action.value,
                    "safe": safe_action.value,
                    "reward": round(t.reward, 4),
                }
            )

        if result.blocked_actions:
            rank_by_action = {action: rank for rank, action in enumerate(candidates, start=1)}
            for blocked in result.blocked_actions:
                blocked_rows.append(
                    {
                        "call_id": t.call_id,
                        "turn_index": t.turn_index,
                        "stage": t.state_features.get("conversation_stage", "UNKNOWN"),
                        "historical_action": t.action.value,
                        "baseline_action": baseline_action.value,
                        "learned_action": learned_action.value,
                        "safe_action": safe_action.value,
                        "blocked_action": blocked.action.value,
                        "blocked_candidate_rank": rank_by_action.get(blocked.action),
                        "blocked_top_recommendation": blocked.action == learned_action,
                        "reason": blocked.reason,
                    }
                )

    blocked_df = pd.DataFrame(blocked_rows)
    blocked_df.to_csv(blocked_actions_path, index=False)

    lines = [
        "# Policy Inspection",
        "",
        "This report compares the logged behaviour, baseline policies, the raw learned FQI "
        "policy, the safety-wrapped learned policy, and the conservative deployable policy.",
        "",
        "> " + DEPLOYMENT_NOTE,
        "",
        "## Policy Roles",
        "",
        "- **Logged / historical policy**: actions observed in the transcripts.",
        "- **Most-common baseline**: per-stage mode of logged actions.",
        "- **Behavior cloning baseline**: supervised imitation of logged actions (see metrics JSON).",
        "- **Raw learned FQI policy**: offline RL recommendation used for analysis, not direct deployment.",
        "- **Safety-wrapped learned policy**: raw learned action filtered through `configs/safety_rules.yaml`.",
        "- **Conservative deployable policy**: baseline-first; accepts learned overrides only when "
        "Q-advantage, logged support, and safety constraints agree.",
        "",
        "## Top Learned Action By Stage",
        "",
    ]
    for stage, action in _top_actions_by_stage(learned_actions, transitions).items():
        lines.append(f"- **{stage}**: `{action}`")
    lines.extend(["", "## Top Safe Action By Stage", ""])
    for stage, action in _top_actions_by_stage(safe_actions, transitions).items():
        lines.append(f"- **{stage}**: `{action}`")

    if deployable_actions is not None:
        lines.extend(["", "## Top Deployable Action By Stage", ""])
        for stage, action in _top_actions_by_stage(deployable_actions, transitions).items():
            lines.append(f"- **{stage}**: `{action}`")

        override_examples = [
            record
            for record in deployable_policy.decision_records
            if record.accepted_override
        ][:max_examples]
        reject_examples = [
            record
            for record in deployable_policy.decision_records
            if record.learned_action != record.baseline_action and not record.accepted_override
        ][:max_examples]
        lines.extend(
            [
                "",
                "## Deployable Override Decisions",
                "",
                f"Accepted overrides (up to {max_examples}): **{len(override_examples)}** shown.",
                "",
            ]
        )
        for record in override_examples:
            lines.append(
                "- "
                f"`{record.call_id}` turn `{record.turn_index}` stage `{record.stage}`: "
                f"baseline `{record.baseline_action}` -> deployable `{record.deployable_action}` "
                f"(learned `{record.learned_action}`, q_advantage {record.q_advantage})."
            )
        lines.extend(
            [
                "",
                f"Rejected overrides (up to {max_examples}): **{len(reject_examples)}** shown.",
                "",
            ]
        )
        for record in reject_examples:
            lines.append(
                "- "
                f"`{record.call_id}` turn `{record.turn_index}` stage `{record.stage}`: "
                f"kept baseline `{record.baseline_action}` instead of learned "
                f"`{record.learned_action}` ({record.rejection_reason})."
            )

    concrete_examples, example_notes = collect_policy_examples(
        calls,
        transitions,
        baseline_policy,
        learned_policy,
        deployable_policy,
        safe_policy,
        max_examples=8,
    )
    lines.extend(format_concrete_examples_section(concrete_examples, example_notes))

    lines.extend(
        [
            "",
            "## Changed Decisions",
            "",
            f"Showing up to {max_examples} examples where the learned policy differs from the baseline.",
            "",
        ]
    )
    for ex in changed_examples:
        lines.append(
            "- "
            f"`{ex['call_id']}` turn `{ex['turn_index']}` stage `{ex['stage']}`: "
            f"historical `{ex['historical']}`, baseline `{ex['baseline']}`, "
            f"learned `{ex['learned']}`, safe `{ex['safe']}` (logged reward {ex['reward']})."
        )

    lines.extend(
        [
            "",
            "## Blocked Unsafe Recommendations",
            "",
            f"Total blocked candidate actions: **{len(blocked_rows)}**.",
            f"Learned top-1 recommendations changed by safety: **{top_recommendation_changed}**.",
            "",
        ]
    )
    if top_recommendation_changed == 0:
        lines.extend(
            [
                "A zero top-1 change count means the guardrails still mattered: they removed unsafe lower-ranked candidate recommendations from the policy's action set, even though the highest-ranked action was already allowed.",
                "",
            ]
        )
    else:
        lines.extend(
            [
                "The safety layer changed top-1 learned recommendations in the states counted above; those are the highest-priority human-review examples.",
                "",
            ]
        )
    for row in blocked_rows[:max_examples]:
        lines.append(
            "- "
            f"`{row['call_id']}` turn `{row['turn_index']}` stage `{row['stage']}`: "
            f"blocked `{row['blocked_action']}` because `{row['reason']}`; "
            f"learned `{row['learned_action']}` -> safe `{row['safe_action']}`."
        )

    lines.extend(
        [
            "",
            "## Human-Control Notes",
            "",
            "- Safety rules are loaded from `configs/safety_rules.yaml` and can be edited without retraining.",
            "- The active policy is versioned separately from model training artifacts, so rollback is a file-level operation.",
            "- Blocked recommendations are evidence that the learned policy still requires a human gate before deployment.",
            "",
        ]
    )
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return blocked_df
