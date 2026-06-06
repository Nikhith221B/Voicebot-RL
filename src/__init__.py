"""Voicebot RL — conservative offline RL for turn-level dialogue policy learning.

This package learns a *better* turn-level dialogue policy for a real-estate outbound
voicebot from historical, unlabelled call transcripts. It is an offline reinforcement
learning system: it never explores on live users, it estimates policy value before
deployment, and it keeps a human in control of what the policy is allowed to do.

The pipeline (assembled in :mod:`src.train`) flows through:

    parser -> action_mapper -> state_builder -> reward -> transitions
           -> behavior_policy (baselines) -> offline_rl (Fitted Q Iteration)
           -> evaluation -> safety -> inspect_policy

Each module is intentionally small, typed, and independently testable so the learning
core can be exercised without running the full stack.
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__"]
