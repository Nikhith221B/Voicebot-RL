"""End-to-end training pipeline and CLI entry point.

This is the single documented command that learns a policy from raw transcripts and
produces evidence it improved over the data-generating baseline::

    python -m src.train --data data/raw --out runs/final

Pipeline steps:

    1. Parse transcripts
    2. Map bot utterances to dialogue actions
    3. Build MDP states at each bot decision point
    4. Score rewards and build transitions
    5. Train baseline policies
    6. Train conservative offline RL (Fitted Q Iteration)
    7. Offline policy evaluation and support diagnostics
    8. Safety wrapper and human-control artifacts
    9. Policy inspection and artifact validation
    10. Write all artifacts to ``--out``
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from src.action_mapper import map_bot_text_to_action
from src.action_space import DialogueAction
from src.behavior_policy import BehaviorCloningPolicy, MostCommonActionByStagePolicy
from src.conservative_policy import (
    ConservativeDeployablePolicy,
    DEPLOYMENT_NOTE,
    evaluate_deployable_policy,
    save_deployable_policy_json,
    save_deployment_comparison_csv,
)
from src.evaluation import (
    build_immediate_reward_model,
    distribution_shift_report,
    enrich_offline_eval_reliability,
    evaluate_policy,
    offline_evaluation_report,
)
from src.inspect_policy import generate_policy_inspection
from src.io_utils import save_dataframe
from src.offline_rl import FittedQIterationPolicy
from src.parser import parse_transcript_dir_with_stats
from src.reporting import write_reward_component_artifacts
from src.reward import load_reward_config
from src.safety import RollbackManager, SafePolicyWrapper, load_safety_config
from src.schemas import Call, DialogueState, ParsedDatasetStats, Speaker, Transition
from src.state_builder import build_states_for_call, state_to_features
from src.transitions import (
    build_transitions,
    reward_component_summary,
    transitions_to_dataframe,
)

logger = logging.getLogger("voicebot_rl.train")

# Above this UNKNOWN-action rate we warn that the mapping rules need attention.
UNKNOWN_ACTION_WARN_THRESHOLD = 0.15

# Default configuration — kept here (and overridable via CLI) rather than as magic
# numbers scattered through the pipeline.
DEFAULT_DATA_DIR = "data/raw"
DEFAULT_OUT_DIR = "runs/final"
DEFAULT_REWARD_CONFIG = "configs/reward.yaml"
DEFAULT_SAFETY_CONFIG = "configs/safety_rules.yaml"
DEFAULT_GAMMA = 0.95
DEFAULT_ITERATIONS = 30
DEFAULT_MIN_ACTION_SUPPORT = 5
DEFAULT_SEED = 42

EXPECTED_OUTPUTS = [
    "parsed_calls.jsonl",
    "action_distribution.csv",
    "reward_component_summary.csv",
    "reward_component_totals.csv",
    "reward_components.png",
    "baseline_metrics.json",
    "behavior_cloning_metrics.json",
    "learned_policy_metrics.json",
    "offline_eval.json",
    "support_diagnostics.json",
    "policy_comparison.csv",
    "deployable_policy.json",
    "conservative_policy_metrics.json",
    "deployment_policy_comparison.csv",
    "policy.json",
    "q_training_curve.csv",
    "learning_curve.png",
    "policy_inspection.md",
    "blocked_actions_report.csv",
    "rollback_manifest.json",
    "active_policy.json",
    "distribution_shift_report.json",
    "io_metadata.json",
]


@dataclass(frozen=True)
class TrainConfig:
    """Resolved configuration for one pipeline run."""

    data_dir: Path
    out_dir: Path
    reward_config: Path
    safety_config: Path
    gamma: float
    iterations: int
    min_action_support: int
    seed: int
    log_level: str


def build_arg_parser() -> argparse.ArgumentParser:
    """Construct the command-line argument parser for the training pipeline."""
    parser = argparse.ArgumentParser(
        prog="python -m src.train",
        description=(
            "Conservative offline RL for a turn-level voicebot dialogue policy. "
            "Learns a policy from raw call transcripts and produces an offline "
            "estimate of its value, with uncertainty, before any deployment."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(DEFAULT_DATA_DIR),
        help="Directory containing raw transcript .txt files.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(DEFAULT_OUT_DIR),
        help="Output directory for all run artifacts.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(DEFAULT_REWARD_CONFIG),
        dest="reward_config",
        help="Reward configuration YAML file.",
    )
    parser.add_argument(
        "--safety-config",
        type=Path,
        default=Path(DEFAULT_SAFETY_CONFIG),
        help="Safety rules configuration YAML file.",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=DEFAULT_GAMMA,
        help="Discount factor for offline RL.",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=DEFAULT_ITERATIONS,
        help="Number of Fitted Q Iteration steps.",
    )
    parser.add_argument(
        "--min-action-support",
        type=int,
        default=DEFAULT_MIN_ACTION_SUPPORT,
        help="Minimum logged support before an action is trusted by the policy.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity.",
    )
    return parser


def configure_logging(level: str) -> None:
    """Set up basic, readable logging for the pipeline."""
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def parse_args(argv: list[str] | None = None) -> TrainConfig:
    """Parse command-line arguments into a typed :class:`TrainConfig`."""
    parser = build_arg_parser()
    ns = parser.parse_args(argv)
    return TrainConfig(
        data_dir=ns.data,
        out_dir=ns.out,
        reward_config=ns.reward_config,
        safety_config=ns.safety_config,
        gamma=ns.gamma,
        iterations=ns.iterations,
        min_action_support=ns.min_action_support,
        seed=ns.seed,
        log_level=ns.log_level,
    )


def write_parsed_calls_jsonl(calls: list[Call], path: Path) -> None:
    """Write parsed calls to a JSONL file (one JSON-serialized ``Call`` per line)."""
    with path.open("w", encoding="utf-8") as fh:
        for call in calls:
            fh.write(call.model_dump_json())
            fh.write("\n")


def log_dataset_stats(stats: ParsedDatasetStats) -> None:
    """Log the corpus-level parsing summary."""
    logger.info("Parsed %d/%d transcript files (%d failed).",
                stats.n_parsed_calls, stats.n_files, stats.n_failed_files)
    logger.info("Total turns        : %d", stats.n_turns)
    logger.info("  bot turns        : %d", stats.n_bot_turns)
    logger.info("  customer turns   : %d", stats.n_customer_turns)
    logger.info("  unknown-speaker  : %d", stats.n_unknown_turns)
    logger.info("Avg turns per call : %.2f", stats.avg_turns_per_call)
    if stats.n_empty_calls:
        logger.warning("%d parsed calls had zero turns.", stats.n_empty_calls)


def map_bot_actions(calls: list[Call]) -> Counter[str]:
    """Map every bot turn to a dialogue action and return the action distribution."""
    counts: Counter[str] = Counter()
    for call in calls:
        for turn in call.turns:
            if turn.speaker is Speaker.BOT:
                action = map_bot_text_to_action(turn.text)
                counts[action.value] += 1
    return counts


def write_action_distribution_csv(counts: Counter[str], path: Path) -> None:
    """Write the action distribution (count + percentage) sorted by frequency."""
    total = sum(counts.values())
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["action", "count", "percentage"])
        for action, count in counts.most_common():
            pct = (100.0 * count / total) if total else 0.0
            writer.writerow([action, count, f"{pct:.2f}"])


def log_action_distribution(counts: Counter[str]) -> None:
    """Log the top actions and the UNKNOWN rate, warning if UNKNOWN is high."""
    total = sum(counts.values())
    logger.info("Mapped %d bot turns to %d distinct actions.", total, len(counts))
    for action, count in counts.most_common(8):
        pct = (100.0 * count / total) if total else 0.0
        logger.info("  %-30s %6d  (%5.1f%%)", action, count, pct)

    unknown = counts.get(DialogueAction.UNKNOWN.value, 0)
    unknown_rate = (unknown / total) if total else 0.0
    logger.info("UNKNOWN action rate : %.1f%% (%d/%d)", 100.0 * unknown_rate, unknown, total)
    if unknown_rate > UNKNOWN_ACTION_WARN_THRESHOLD:
        logger.warning(
            "UNKNOWN action rate %.1f%% exceeds %.0f%%: the action-mapping rules likely "
            "need more coverage.",
            100.0 * unknown_rate,
            100.0 * UNKNOWN_ACTION_WARN_THRESHOLD,
        )


def build_all_states(calls: list[Call]) -> list[DialogueState]:
    """Build the pre-action state for every bot decision point across all calls."""
    states: list[DialogueState] = []
    for call in calls:
        states.extend(state for _, state in build_states_for_call(call))
    return states


def log_state_summary(states: list[DialogueState]) -> None:
    """Log a sanity summary of the built states (stage mix + slot coverage)."""
    n = len(states)
    logger.info("Built %d states (one per bot decision point).", n)
    if n == 0:
        return

    stage_counts: Counter[str] = Counter(s.conversation_stage.value for s in states)
    logger.info("Conversation-stage distribution:")
    for stage, count in stage_counts.most_common():
        logger.info("  %-24s %6d  (%5.1f%%)", stage, count, 100.0 * count / n)

    any_slot = sum(1 for s in states if s.num_slots_filled() > 0)
    logger.info(
        "States with >=1 known slot: %d (%.1f%%); with a stop signal: %d; busy: %d.",
        any_slot,
        100.0 * any_slot / n,
        sum(1 for s in states if s.customer_said_stop),
        sum(1 for s in states if s.customer_said_busy),
    )

    # Acceptance check: every state must flatten to the same complete feature schema.
    expected_keys = set(state_to_features(states[0]).keys())
    bad = sum(1 for s in states if set(state_to_features(s).keys()) != expected_keys)
    if bad:
        logger.warning("%d states had an inconsistent feature schema.", bad)
    else:
        logger.info("All states share a consistent %d-field feature schema.", len(expected_keys))


def log_transition_summary(transitions: list[Transition]) -> None:
    """Log a summary of the built transition dataset."""
    n = len(transitions)
    logger.info("Built %d transitions (one per bot turn).", n)
    if n == 0:
        return
    rewards = [t.reward for t in transitions]
    mean_r = sum(rewards) / n
    n_done = sum(1 for t in transitions if t.done)
    logger.info(
        "Reward: mean=%.3f min=%.2f max=%.2f | terminal transitions=%d",
        mean_r, min(rewards), max(rewards), n_done,
    )


def write_json(obj: object, path: Path) -> None:
    """Write a JSON-serializable object to ``path`` with indentation."""
    with path.open("w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False)


def write_learning_curve_png(fqi: FittedQIterationPolicy, path: Path) -> None:
    """Plot the FQI learning curve (estimated value + Bellman delta vs iteration)."""
    import matplotlib

    matplotlib.use("Agg")  # headless backend; never opens a window
    import matplotlib.pyplot as plt

    iters = [s.iteration for s in fqi.training_curve_]
    values = [s.estimated_value for s in fqi.training_curve_]
    deltas = [s.bellman_delta for s in fqi.training_curve_]

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(iters, values, "o-", color="tab:blue", label="Estimated V(s0)")
    ax1.set_xlabel("Fitted Q iteration")
    ax1.set_ylabel("Estimated initial-state value", color="tab:blue")
    ax1.tick_params(axis="y", labelcolor="tab:blue")

    ax2 = ax1.twinx()
    ax2.plot(iters, deltas, "s--", color="tab:red", label="Bellman target change")
    ax2.set_ylabel("Mean |Bellman target change|", color="tab:red")
    ax2.tick_params(axis="y", labelcolor="tab:red")

    fig.suptitle("Conservative Fitted Q Iteration — learning curve")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def verify_expected_outputs(out_dir: Path) -> list[str]:
    """Return expected artifact paths that are missing from ``out_dir``."""
    missing = [name for name in EXPECTED_OUTPUTS if not (out_dir / name).exists()]
    if not (out_dir / "transitions.parquet").exists() and not (out_dir / "transitions.csv").exists():
        missing.append("transitions.parquet or transitions.csv")
    if not (out_dir / "policies" / "policy_v001.json").exists():
        missing.append("policies/policy_v001.json")
    return missing


def log_final_run_summary(
    *,
    stats: ParsedDatasetStats,
    transitions: list[Transition],
    action_counts: Counter[str],
    baseline_metrics: dict,
    learned_metrics: dict,
    conservative_metrics: dict,
    offline_eval: dict,
    support_diag: dict,
    out_dir: Path,
) -> None:
    """Print the end-of-run summary for the training pipeline."""
    logger.info("")
    logger.info("========== FINAL RUN SUMMARY ==========")
    logger.info("Number of calls       : %d", stats.n_parsed_calls)
    logger.info("Number of transitions : %d", len(transitions))
    logger.info("Action distribution   :")
    total_actions = sum(action_counts.values())
    for action, count in action_counts.most_common():
        pct = 100.0 * count / total_actions if total_actions else 0.0
        logger.info("  %-30s %6d  (%5.1f%%)", action, count, pct)
    logger.info("Baseline value        : %.4f", baseline_metrics.get("estimated_immediate_value", 0.0))
    logger.info(
        "Learned immediate val : %.4f",
        learned_metrics.get("estimated_immediate_value", 0.0),
    )
    logger.info("FQE baseline value    : %.4f", offline_eval.get("baseline_value", 0.0))
    logger.info("FQE learned value     : %.4f", offline_eval.get("learned_value", 0.0))
    logger.info(
        "FQE deployable value  : %.4f",
        conservative_metrics.get("fqe_deployable_value", 0.0),
    )
    logger.info(
        "Raw vs baseline disagree : %.1f%%",
        100.0 * conservative_metrics.get("raw_learned_vs_baseline_disagreement_rate", 0.0),
    )
    logger.info(
        "Deployable vs baseline   : %.1f%%",
        100.0 * conservative_metrics.get("deployable_vs_baseline_disagreement_rate", 0.0),
    )
    logger.info(
        "Accepted override rate   : %.1f%%",
        100.0 * conservative_metrics.get("accepted_override_rate", 0.0),
    )
    learned_ci = offline_eval.get("learned_bootstrap_ci", {})
    logger.info(
        "Learned FQE 95%% CI    : [%.4f, %.4f]",
        learned_ci.get("ci_2_5", 0.0),
        learned_ci.get("ci_97_5", 0.0),
    )
    logger.info(
        "Support diagnostics   : low_support=%.1f%% unsupported=%.1f%% disagreement=%.1f%%",
        100.0 * support_diag.get("learned_low_support_rate", 0.0),
        100.0 * support_diag.get("learned_unsupported_rate", 0.0),
        100.0 * support_diag.get("policy_disagreement_rate_from_baseline", 0.0),
    )
    logger.info("Warnings:")
    warnings = offline_eval.get("warnings") or offline_eval.get("reliability_warnings", [])
    if not warnings and conservative_metrics.get("raw_policy_shift_warning"):
        warnings = [conservative_metrics["raw_policy_shift_warning"]]
    if not warnings:
        logger.info("  (none)")
    for warning in warnings:
        logger.warning("  %s", warning)
    missing = verify_expected_outputs(out_dir)
    if missing:
        logger.warning("Missing expected output artifacts: %s", ", ".join(missing))
    else:
        logger.info("Output artifact check : all expected artifacts present")
    logger.info("Output folder         : %s", out_dir.resolve())
    logger.info("=======================================")


def run_pipeline(config: TrainConfig) -> int:
    """Run the end-to-end pipeline.

    Runs from raw transcripts through parsing, MDP construction, reward scoring,
    baselines, conservative FQI, offline evaluation, safety/human control, reports, and
    final artifact validation.

    Returns a process exit code (0 = success).
    """
    logger.info("Voicebot RL offline training pipeline")
    logger.info("Data directory      : %s", config.data_dir)
    logger.info("Output directory    : %s", config.out_dir)
    logger.info("Reward config       : %s", config.reward_config)
    logger.info("Safety config       : %s", config.safety_config)
    logger.info(
        "RL params           : gamma=%.3f iterations=%d min_action_support=%d seed=%d",
        config.gamma,
        config.iterations,
        config.min_action_support,
        config.seed,
    )

    config.out_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Ensured output directory exists: %s", config.out_dir.resolve())

    if not config.data_dir.exists():
        logger.error(
            "Data directory %s does not exist. Place raw .txt transcripts there (or "
            "pass --data) and re-run.",
            config.data_dir,
        )
        return 1

    logger.info("Parsing transcripts...")
    calls, stats = parse_transcript_dir_with_stats(config.data_dir)
    log_dataset_stats(stats)

    if not calls:
        logger.error("No transcripts parsed from %s. Nothing to do.", config.data_dir)
        return 1

    parsed_path = config.out_dir / "parsed_calls.jsonl"
    write_parsed_calls_jsonl(calls, parsed_path)
    logger.info("Wrote %s", parsed_path)

    logger.info("Mapping bot turns to dialogue actions...")
    action_counts = map_bot_actions(calls)
    log_action_distribution(action_counts)
    action_dist_path = config.out_dir / "action_distribution.csv"
    write_action_distribution_csv(action_counts, action_dist_path)
    logger.info("Wrote %s", action_dist_path)

    logger.info("Building MDP states for each bot decision point...")
    states = build_all_states(calls)
    log_state_summary(states)

    logger.info("Building transitions and scoring rewards...")
    reward_config = load_reward_config(config.reward_config)
    logger.info("Loaded reward config from %s", config.reward_config)
    transitions = build_transitions(calls, config=reward_config)
    log_transition_summary(transitions)

    transitions_df = transitions_to_dataframe(transitions)
    transitions_parquet_path = config.out_dir / "transitions.parquet"
    transitions_io = save_dataframe(transitions_df, transitions_parquet_path)
    write_json({"transitions": transitions_io}, config.out_dir / "io_metadata.json")
    logger.info(
        "Wrote transitions as %s (%d rows x %d cols)%s",
        transitions_io["path"],
        transitions_df.shape[0],
        transitions_df.shape[1],
        " [CSV fallback]" if transitions_io.get("fallback_used") else "",
    )

    summary_df = reward_component_summary(transitions)
    summary_path = config.out_dir / "reward_component_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    reward_totals_path = config.out_dir / "reward_component_totals.csv"
    reward_chart_path = config.out_dir / "reward_components.png"
    write_reward_component_artifacts(
        summary_df,
        png_path=reward_chart_path,
        totals_csv_path=reward_totals_path,
    )
    logger.info("Wrote %s, %s, and %s", summary_path, reward_totals_path, reward_chart_path)
    logger.info("Top reward components by absolute total:")
    for _, r in summary_df.head(8).iterrows():
        logger.info("  %-34s n=%-6d total=%+9.1f", r["component"], int(r["times_triggered"]),
                    r["total_reward"])

    logger.info("Training baseline policies...")
    reward_model = build_immediate_reward_model(transitions)

    most_common = MostCommonActionByStagePolicy().fit(transitions)
    baseline_metrics = evaluate_policy(most_common, transitions, reward_model)
    baseline_metrics["top_action_by_stage"] = most_common.top_action_by_stage
    write_json(baseline_metrics, config.out_dir / "baseline_metrics.json")
    logger.info(
        "Most-common-by-stage: logged=%.3f estimated=%.3f disagreement=%.1f%%",
        baseline_metrics["logged_average_reward"],
        baseline_metrics["estimated_immediate_value"],
        100.0 * baseline_metrics["disagreement_rate"],
    )

    n_distinct_actions = len({t.action for t in transitions})
    if n_distinct_actions < 2:
        logger.warning(
            "Only %d distinct action(s) in the data; skipping behavior cloning "
            "(a classifier needs >=2 classes).",
            n_distinct_actions,
        )
        write_json(
            {"policy": "behavior_cloning", "skipped": True,
             "reason": "fewer than 2 distinct actions"},
            config.out_dir / "behavior_cloning_metrics.json",
        )
    else:
        bc = BehaviorCloningPolicy(random_state=config.seed).fit(transitions)
        bc_metrics = evaluate_policy(bc, transitions, reward_model)
        bc_metrics["train_accuracy"] = round(bc.train_accuracy_ or 0.0, 4)
        write_json(bc_metrics, config.out_dir / "behavior_cloning_metrics.json")
        logger.info(
            "Behavior cloning: train_acc=%.3f estimated=%.3f disagreement=%.1f%%",
            bc_metrics["train_accuracy"],
            bc_metrics["estimated_immediate_value"],
            100.0 * bc_metrics["disagreement_rate"],
        )

    logger.info("Training Fitted Q Iteration policy...")
    fqi = FittedQIterationPolicy(
        gamma=config.gamma,
        n_iterations=config.iterations,
        min_action_support=config.min_action_support,
        random_state=config.seed,
        n_jobs=-1,
    ).fit(transitions)

    fqi_metrics = evaluate_policy(fqi, transitions, reward_model)
    state_dicts = [dict(t.state_features) for t in transitions]
    learned_dist = fqi.learned_action_distribution(state_dicts)
    override_rate = fqi.masking_override_rate(state_dicts)
    final_value = fqi.training_curve_[-1].estimated_value if fqi.training_curve_ else 0.0

    logger.info(
        "FQI: estimated=%.3f (logged=%.3f) disagreement=%.1f%% | "
        "final V(s0)=%.3f | masking-override=%.1f%%",
        fqi_metrics["estimated_immediate_value"],
        fqi_metrics["logged_average_reward"],
        100.0 * fqi_metrics["disagreement_rate"],
        final_value,
        100.0 * override_rate,
    )

    # q_training_curve.csv
    curve_path = config.out_dir / "q_training_curve.csv"
    with curve_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["iteration", "bellman_delta", "estimated_value"])
        for s in fqi.training_curve_:
            writer.writerow([s.iteration, f"{s.bellman_delta:.6f}", f"{s.estimated_value:.6f}"])
    logger.info("Wrote %s", curve_path)

    # learning_curve.png
    learning_curve_path = config.out_dir / "learning_curve.png"
    write_learning_curve_png(fqi, learning_curve_path)
    logger.info("Wrote %s", learning_curve_path)

    # policy.json (inspectable, versionable summary of the learned policy)
    policy_doc = {
        "policy": fqi.name,
        "version": 1,
        "hyperparameters": {
            "gamma": config.gamma,
            "n_iterations": config.iterations,
            "min_action_support": config.min_action_support,
            "model": type(fqi.model).__name__,
            "seed": config.seed,
        },
        "action_vocabulary": fqi.actions_,
        "support_by_stage": {s: sorted(a) for s, a in fqi.support_by_stage_.items()},
        "stage_action_counts": fqi.stage_action_counts_,
        "recommended_action_by_stage": fqi.recommended_action_by_stage(state_dicts),
        "learned_action_distribution": learned_dist,
        "final_estimated_value": round(final_value, 4),
        "masking_override_rate": round(override_rate, 4),
        "estimated_immediate_value": fqi_metrics["estimated_immediate_value"],
        "logged_average_reward": fqi_metrics["logged_average_reward"],
        "disagreement_rate": fqi_metrics["disagreement_rate"],
    }
    write_json(policy_doc, config.out_dir / "policy.json")
    write_json(fqi_metrics, config.out_dir / "learned_policy_metrics.json")
    logger.info("Wrote %s and %s",
                config.out_dir / "policy.json", config.out_dir / "learned_policy_metrics.json")

    logger.info("Running offline policy evaluation...")
    offline_eval, support_diag, comparison_df = offline_evaluation_report(
        most_common,
        fqi,
        fqi,
        transitions,
        min_action_support=config.min_action_support,
        n_bootstrap=300,
        seed=config.seed,
    )
    write_json(support_diag, config.out_dir / "support_diagnostics.json")
    comparison_path = config.out_dir / "policy_comparison.csv"
    comparison_df.to_csv(comparison_path, index=False)
    logger.info(
        "FQE: baseline=%.3f learned=%.3f improvement=%+.3f | learned CI=[%.3f, %.3f]",
        offline_eval["baseline_value"],
        offline_eval["learned_value"],
        offline_eval["estimated_improvement"],
        offline_eval["learned_bootstrap_ci"]["ci_2_5"],
        offline_eval["learned_bootstrap_ci"]["ci_97_5"],
    )
    logger.info(
        "Support diagnostics: low_support=%.1f%% unsupported=%.1f%% disagreement=%.1f%%",
        100.0 * support_diag["learned_low_support_rate"],
        100.0 * support_diag["learned_unsupported_rate"],
        100.0 * support_diag["policy_disagreement_rate_from_baseline"],
    )
    shift_report = distribution_shift_report(fqi, transitions)
    write_json(shift_report, config.out_dir / "distribution_shift_report.json")
    for warning in shift_report.get("reliability_warnings", []):
        if warning not in offline_eval["reliability_warnings"]:
            offline_eval["reliability_warnings"].append(warning)
    logger.info(
        "Distribution shift: overall TVD=%.3f flagged_stages=%s",
        shift_report.get("overall", {}).get("total_variation_distance", 0.0),
        shift_report.get("flagged_stages", []),
    )
    for warning in offline_eval["reliability_warnings"]:
        logger.warning("Offline evaluation warning: %s", warning)
    logger.info(
        "Wrote %s, %s, %s, and %s",
        config.out_dir / "offline_eval.json",
        config.out_dir / "support_diagnostics.json",
        config.out_dir / "distribution_shift_report.json",
        comparison_path,
    )

    logger.info("Building conservative deployable policy...")
    safety_config = load_safety_config(config.safety_config)
    deployable_policy = ConservativeDeployablePolicy(
        most_common,
        fqi,
        safety_config,
        transitions,
        min_stage_action_support=config.min_action_support,
    )
    conservative_metrics = evaluate_deployable_policy(
        deployable_policy,
        most_common,
        fqi,
        transitions,
        reward_model,
    )
    save_deployable_policy_json(
        deployable_policy,
        conservative_metrics,
        config.out_dir / "deployable_policy.json",
    )
    write_json(conservative_metrics, config.out_dir / "conservative_policy_metrics.json")
    save_deployment_comparison_csv(
        deployable_policy.decision_records,
        config.out_dir / "deployment_policy_comparison.csv",
    )
    deployable_fqe = conservative_metrics["fqe_deployable_value"]
    offline_eval["deployable_policy"] = deployable_policy.name
    offline_eval["deployable_value"] = deployable_fqe
    offline_eval["deployable_estimated_improvement"] = round(
        deployable_fqe - offline_eval["baseline_value"],
        4,
    )
    offline_eval["deployment_note"] = DEPLOYMENT_NOTE
    enrich_offline_eval_reliability(
        offline_eval,
        transitions,
        most_common,
        deployable_policy,
        conservative_metrics,
        reward_model,
        n_bootstrap=300,
        seed=config.seed,
    )
    write_json(offline_eval, config.out_dir / "offline_eval.json")
    logger.info(
        "Deployable policy: raw disagree=%.1f%% deployable disagree=%.1f%% "
        "accepted_override=%.1f%% FQE=%.3f",
        100.0 * conservative_metrics["raw_learned_vs_baseline_disagreement_rate"],
        100.0 * conservative_metrics["deployable_vs_baseline_disagreement_rate"],
        100.0 * conservative_metrics["accepted_override_rate"],
        deployable_fqe,
    )
    logger.info(
        "Wrote %s, %s, and %s",
        config.out_dir / "deployable_policy.json",
        config.out_dir / "conservative_policy_metrics.json",
        config.out_dir / "deployment_policy_comparison.csv",
    )

    logger.info("Applying safety layer and writing human-control artifacts...")
    safe_policy = SafePolicyWrapper(
        fqi,
        safety_config,
        action_vocabulary=[DialogueAction(a) for a in fqi.actions_],
    )
    blocked_df = generate_policy_inspection(
        calls,
        transitions,
        most_common,
        fqi,
        safe_policy,
        deployable_policy=deployable_policy,
        report_path=config.out_dir / "policy_inspection.md",
        blocked_actions_path=config.out_dir / "blocked_actions_report.csv",
    )
    versioned_policy_doc = dict(policy_doc)
    versioned_policy_doc["human_control"] = {
        "safety_config": str(config.safety_config),
        "blocked_candidate_actions": int(len(blocked_df)),
        "inspection_report": "policy_inspection.md",
        "blocked_actions_report": "blocked_actions_report.csv",
    }
    rollback_manifest = RollbackManager(config.out_dir).save_policy_version(versioned_policy_doc)
    write_json(rollback_manifest, config.out_dir / "rollback_manifest.json")
    logger.info(
        "Safety layer blocked %d candidate actions; wrote policy_inspection.md, "
        "blocked_actions_report.csv, active_policy.json, and rollback_manifest.json",
        len(blocked_df),
    )

    log_final_run_summary(
        stats=stats,
        transitions=transitions,
        action_counts=action_counts,
        baseline_metrics=baseline_metrics,
        learned_metrics=fqi_metrics,
        conservative_metrics=conservative_metrics,
        offline_eval=offline_eval,
        support_diag=support_diag,
        out_dir=config.out_dir,
    )

    logger.info("Pipeline complete. Outputs in %s", config.out_dir)
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Returns a process exit code."""
    config = parse_args(argv)
    configure_logging(config.log_level)
    return run_pipeline(config)


if __name__ == "__main__":
    sys.exit(main())
