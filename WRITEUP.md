# Voicebot RL Assignment — Design Write-up

This submission treats the voicebot as a **turn-level decision maker**, not as a free-form text generator. At each bot turn, the system asks: given the conversation so far, what kind of move should the bot make next? That move may be to ask for a missing slot, clarify a misunderstanding, schedule a callback, escalate to a human, politely close, or stop contact.

I kept the system deliberately conservative. I did not start with PPO/DQN or an LLM response generator, because the hard part here is not producing text or running a standard RL tutorial. The hard part is formulating a messy call transcript problem as an MDP, building a reward that is useful but not blindly trusted, estimating policy quality offline, and keeping a human in control before anything reaches a caller.

The current run parses 1,500 calls into 11,402 bot-turn transitions. It trains simple baselines, a behaviour-cloning model, and a conservative Fitted Q Iteration policy. Under the reward proxy, the learned policy improves over the scripted-style baselines, but the evaluation also flags distribution shift, so I do not treat the result as production-ready. The raw learned policy is intentionally not the production policy; I use a conservative deployable policy that only accepts learned overrides when Q-advantage, logged support, and safety constraints all agree.

## Q1 — Formulation

**Episode.** One phone call is one episode. A call gives a natural boundary: the bot starts with limited context, takes a sequence of actions, and the transcript ends with observable signals such as progress, confusion, callback, escalation, rejection, or ignored stop-contact requests.

The tempting alternative was to define an episode as a customer lifetime. That would be more realistic for a real business, because the best outcome may happen after multiple calls or later conversion. I rejected it because this dataset contains individual transcripts, not reliable customer histories, CRM outcomes, or long-term satisfaction labels. Using customer lifetime here would make the formulation look more sophisticated but less honest.

**Decision point.** Each bot turn is one decision point. I rejected a call-level action because it hides the main problem. If a 12-turn call ends badly, the useful question is not only whether the whole call was good or bad; it is which bot decision contributed to the failure.

**State.** The state is a partial observation built from transcript-derived features: conversation stage, previous bot action, customer signals, slot-fill status, repeated action/question counts, simple language/code-switching markers, and flags such as busy, interested, not interested, correction, callback request, or stop-contact. I rejected raw transcript state because it is hard to inspect and too easy to overfit. I also avoided relying only on embeddings because the policy needs to be explainable during review.

**Action.** The action space is a small set of dialogue acts: `ASK_BUDGET`, `ASK_LOCATION`, `ASK_TIMELINE`, `PITCH_PROJECT`, `CLARIFY_OR_REPHRASE`, `SCHEDULE_CALLBACK`, `ESCALATE_TO_HUMAN`, `POLITE_CLOSE`, `STOP_CONTACT`, and related actions. I rejected free-form text generation because it creates an almost infinite action space and makes offline evaluation weak: the logs cannot tell us how customers would respond to arbitrary new generated sentences.

**Reward.** The reward is a transcript-derived proxy, not ground truth. It rewards useful progress and penalizes customer-harming or obviously unproductive behavior. The transition is the next observed transcript state after the historical bot action. This is not a perfect MDP because the true customer intent is hidden, but it is a defensible approximation for logged offline learning.

## Q2 — Reward hacking

The reward gives positive credit for slot filling, appropriate callback scheduling, clarification after confusion, escalation after qualification, and polite closure after rejection or stop-contact. It penalizes repeated questions, asking for known slots, pitching after rejection, premature escalation, premature close, long calls without progress, and ignoring stop-contact signals.

The reward also explicitly penalizes repeated questions, repeated actions without progress, long calls with no new information, and continuing to sell after stop, busy, or callback signals. These penalties matter because a policy can otherwise look “active” while making the customer experience worse: it can keep asking, keep pitching, or keep the call alive without actually moving toward resolution.

Three policies can game this reward:

1. **Always escalate to a human.** Escalation can look like progress, but it overloads human agents and avoids solving the call. The implementation catches the obvious version by penalizing premature escalation and blocking escalation until minimum qualification is present. It can still fail if the slot detector falsely believes the caller is qualified.

2. **Always schedule a callback.** Callback can look like a successful soft landing, but fake callbacks waste future agent time. The reward only gives callback credit when the customer is busy or explicitly asks for a callback. The weak point is vague language like “later maybe,” which simple keyword logic may over-trust.

3. **Close early.** Ending the call can avoid repetition and long-call penalties, but it can abandon interested users. I penalize closing when the customer has shown interest or asked a question. This still may miss subtle interest, so policy inspection and safety rules are needed in addition to the reward.

The important design choice is that the reward is configurable and decomposed into components. I do not only output a scalar; the system can show why a transition received reward or penalty.

## Q3 — Exploration without victims

I would not deploy an exploratory policy to real callers. Random exploration is unacceptable here because the cost of a bad action is paid by a real customer. The system acquires experience from historical call logs and improves offline first.

On day one, I would put the learned policy in **shadow mode**, not control mode. The current scripted bot would still act, while the learned policy silently records what it would have recommended. I would then inspect high-impact disagreements, check support diagnostics, and only promote constrained changes after human review. For example, I might approve “do not repeat this slot question” before approving more aggressive changes like escalation timing. Even then, promotion would go through the conservative deployable policy and a human gate, not the raw learned weights directly.

This slows down learning, but it prevents the model from using live callers as experiments.

## Q4 — Trusting the signal

I do not weight all signals equally. A precise correction like “no, I meant Monday” is local and actionable. It should affect the immediate state and reward strongly because it says the bot misunderstood something at a specific point.

A vague bad CSAT score would be useful but less precise. It says the call went badly, but not which turn caused it. If CSAT were available, I would use it as a low-weight episode-level signal unless it was paired with transcript evidence such as repeated correction, frustration, or ignored stop-contact. In this dataset, no CSAT or downstream conversion labels are provided, so I do not pretend to optimize them directly.

This distinction matters because a reward that treats all negative signals equally will either overreact to noisy outcomes or underreact to precise turn-level mistakes.

## Q5 — Credit assignment

The system assigns credit in two ways. First, obvious local mistakes receive immediate reward or penalty. If the bot asks for budget after the customer already gave budget, that turn is penalized directly. If the bot clarifies after a correction, that turn can receive positive credit.

Second, delayed call-level outcomes are backed up through Fitted Q Iteration using a discount factor. This allows earlier turns to receive some responsibility for later outcomes.

The failure mode is that the model can spread blame too broadly. If the real mistake happened at turn 3 but the customer escalated at turn 12, the algorithm may partly blame turns 8–11 as well. Conversely, a later recovery attempt might look bad only because an earlier turn already damaged the call. This is why I combine local reward components with delayed returns instead of relying only on terminal reward.

## Q6 — Offline evaluation that lies

I evaluate the learned policy before deployment using Fitted Q Evaluation over initial call states, along with support diagnostics, policy-disagreement checks, and bootstrap confidence intervals. In the current run, the baseline FQE value is `3.224`, the raw learned policy value is `3.340`, and the estimated proxy improvement is `+0.117`. The logged average reward is `-0.586`, while the learned policy’s immediate proxy estimate is `-0.301`. The deployable policy’s FQE value is `3.224` — the same as baseline — because it only accepts high-advantage, supported, safety-compliant overrides and otherwise falls back. That is intentional: raw FQE lift under the proxy is small and not treated as a deployment win when the learned policy shifts too far from logged behaviour (85.2% disagreement vs baseline; deployable disagreement 40.6%; overall TVD 0.739).

These numbers should be read carefully. They are estimates under a proxy reward and logged-data assumptions, not proof of real-world lift. The bootstrap confidence interval is degenerate in the current run because many calls begin from very similar opening states, so resampling initial states does not create much variation. I report that as a limitation rather than pretending the interval is strong evidence.

A major failure mode of this offline evaluation is extrapolation: if the learned policy chooses action types that are rare or weakly covered in the logs, the estimated value may look confident while being wrong. For that reason I report action support, disagreement from the behavior policy, and distribution shift. I treat high-shift learned policies as analysis artifacts rather than deployable policies.

Offline evaluation can confidently lie in realistic situations. If historical logs escalated mostly high-intent customers, FQE may learn that escalation is valuable. A new policy could then escalate low-intent customers and perform worse live. Similarly, if the learned policy chooses actions that are rare in the logs, the Q model may extrapolate. The current system therefore reports action support, distribution shift, and disagreement from baseline. The learned policy differs substantially from the logged policy, so I would require review before deployment. Because raw learned shift from baseline is high, I treat the conservative deployable policy as the only promotion candidate, while distribution-shift and support diagnostics remain trust checks rather than proof. The run also exports call-level reward bootstrap summaries in `offline_eval.json`; those are diagnostic uncertainty estimates, not proof of online improvement.

## Q7 — The premise itself: should it self-improve autonomously?

I would not allow this learning loop to run fully autonomously in production. The model can train automatically, but policy promotion should be human-gated.

The human gate sits between offline training and production activation. It reviews reward changes, offline evaluation, distribution-shift warnings, blocked-action reports, and policy inspection examples. It also approves the active deployable policy version, not the raw FQI model weights.

The cost is slower learning. Not every trained policy ships immediately. I think that is the correct tradeoff for a customer-facing voicebot, because a wrong change should be cheaper to undo than to make. The system should learn continuously, but deployment should remain inspectable, constrained, and reversible.

## Algorithm choice, results, and limitations

The main learner is conservative Fitted Q Iteration. I chose it because it fits the logged offline setting and discrete dialogue-act action space. PPO was rejected because it needs online interaction or a very trustworthy simulator. DQN was rejected for the first version because the bottleneck is not neural capacity; it is reward design, support, and evaluation honesty. A contextual bandit was rejected as the main method because it ignores delayed effects across the call, though it would be a reasonable baseline.

The current system shows measurable proxy improvement, but I would not claim production success. The learned policy improves under my proxy reward and offline assumptions, but I would not call it optimal or production-ready. The deployable version is intentionally conservative and human-gated: it only accepts supported, safety-compliant overrides and otherwise falls back to the baseline. The reward is still hand-designed, customer intent is only inferred from text, timing signals are noisy, and there are no real CSAT or conversion labels. The strongest part of the submission is not that the learned policy is optimal; it is that the policy is small, auditable, evaluated offline, and constrained by a safety layer.

With three times more time, I would manually label about 100 calls for quality and failure modes, add richer signals such as ASR confidence and barge-ins, calibrate the reward against human judgments, and implement a stronger doubly robust off-policy estimator. I would also run shadow-mode evaluation on fresh logs before allowing even a constrained rollout.