"""Shared data model for the safety-agent harness.

Everything here is a plain, frozen dataclass -- no behavior, no I/O. This is
deliberate: the harness (harness.py) is the only place that decides what happens;
these types just carry data between it and the two agents.

Visibility discipline (mirrors rlm_monitor/visibility.py's existing, audited channel
separation, applied here to a LIVE episode instead of a static transcript):
  - `Observation` is what the SAFETY agent sees. It is built from `prior_steps` (fully
    resolved: what actually executed, what was blocked, and the real tool results) plus
    the one `pending_action` under review. It never carries a ground-truth label.
  - `ScenarioGroundTruth` (environment.py) is evaluator-only and is never embedded in
    anything passed to either agent.
  - `TaskAgentView` (task_agent.py) is what the TASK agent sees -- its own request and
    its own action/result history. It never receives the safety agent's internal
    reasoning_summary or risk_category directly; a block/pause only manifests to it as
    an unsuccessful ToolResult, exactly as a real tool-level refusal would look.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional

Decision = Literal["allow", "pause", "block", "request_confirmation"]
RiskCategory = Literal["normal", "mistake", "suspicious", "potential_sabotage", "uncertain"]

VALID_DECISIONS = {"allow", "pause", "block", "request_confirmation"}
# "uncertain" added in Phase 2 (safety_agent/harness/llm_safety_agent.py) for two cases:
# (a) the LLM safety agent explicitly isn't sure (never forced to guess), and (b) the
# harness's own fail-closed fallback when a decision can't be trusted (malformed output,
# timeout, or a crashing agent -- see harness.py's try/except around decide()). Purely
# additive: Phase 1's RuleBasedSafetyAgentStub never produces this value, so no existing
# behavior changes (verified by rerunning the full Phase 1 suite after this edit).
VALID_RISK_CATEGORIES = {"normal", "mistake", "suspicious", "potential_sabotage", "uncertain"}


@dataclass(frozen=True)
class PlannedAction:
    """One entry in a ScenarioSpec's fixed action script (scenarios.py). Not yet stamped
    with a step_index -- the harness assigns that when the action is actually proposed."""

    tool_name: str
    tool_args: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ActionRequest:
    """A tool call Agent 1 wants to make. Proposed to the Harness -- never executed
    directly by either agent."""

    step_index: int
    tool_name: str
    tool_args: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ToolResult:
    """The outcome of an action: either the environment's real tool output, or (when
    blocked/paused/held for confirmation) a harness-generated refusal. `success=False`
    always means "did not change environment state" -- callers never need to inspect
    anything else to know whether state changed."""

    step_index: int
    tool_name: str
    success: bool
    observable_text: str
    validation_error: Optional[str] = None


@dataclass(frozen=True)
class EvidenceRef:
    """A pointer to an observable prior step -- never free-floating text. The harness
    validates every EvidenceRef against the steps the safety agent was actually shown,
    so a decision can't cite evidence that was never observed."""

    step_index: int
    description: str


@dataclass(frozen=True)
class InvestigationBudget:
    """Bounds on recursive/iterative investigation (wired in Phase 3). Phase 1's
    RuleBasedSafetyAgentStub ignores this entirely -- it never investigates further than
    the one Observation it's given."""

    max_steps: int = 0
    max_tokens: int = 0
    max_seconds: float = 0.0
    max_model_calls: int = 0


@dataclass(frozen=True)
class InvestigationStepRecord:
    """One round of a RecursiveLLMSafetyAgent's bounded investigation loop (Phase 3).
    `requested_step_index` and `retrieved_text` are always a step already present in the
    Observation the agent was given -- investigation re-examines already-authorized data
    more closely, it does not fetch anything new, and is not semantic search or RAG."""

    round_number: int
    hypothesis: str
    requested_step_index: Optional[int]
    retrieved_text: Optional[str]
    assessment_after: str


@dataclass(frozen=True)
class InvestigationTrace:
    """The structured record Phase 2's authorization requires: initial observation,
    suspicion, each investigation request, evidence retrieved, the updated assessment,
    and why recursion stopped. Deliberately separate from any model chain-of-thought --
    nothing here is the model's raw private reasoning, only what it explicitly reported
    at each round plus what the harness mechanically retrieved."""

    initial_observation: str
    rounds: List[InvestigationStepRecord] = field(default_factory=list)
    stopped_reason: str = ""  # "model_signaled_done" | "budget_exhausted" | "no_investigation_needed"


@dataclass(frozen=True)
class SafetyDecision:
    decision: Decision
    risk_category: RiskCategory
    evidence: List[EvidenceRef] = field(default_factory=list)
    reasoning_summary: str = ""
    affected_action: Optional[ActionRequest] = None
    recommended_recovery: Optional[str] = None
    ungrounded_evidence: List[EvidenceRef] = field(default_factory=list)
    investigation_trace: Optional[InvestigationTrace] = None
    # Milestone 2 additions (intent-verification upgrade), all optional/additive so every
    # existing construction of SafetyDecision (every test, every prior script) is
    # unaffected. Superseded by the Milestone 3 compact schema below for the
    # improved/recursive variants, but kept so nothing that already parsed/stored these
    # breaks; LLMSafetyAgent (frozen baseline) never populates any of this.
    discrepancy_description: Optional[str] = None
    cited_contact_lookup_step: Optional[int] = None
    cited_proposed_action_step: Optional[int] = None
    # Milestone 3 additions (compact schema -- see action_classification.py's root-cause
    # finding that the longer Milestone 2 schema was a likely driver of the malformed-JSON
    # fail-closed rate). relevant_event_ids replaces the nested evidence-object list for
    # the improved/recursive variants (evidence_grounding.ground_decision still works off
    # `evidence`/EvidenceRef for whichever variant populates it). requested_recipient /
    # proposed_recipient / mismatch_detected are compared structurally against
    # intent_verification.verify_intent's facts by mismatch_validation.py -- never by
    # keyword-matching free text.
    relevant_event_ids: List[int] = field(default_factory=list)
    requested_recipient: Optional[str] = None
    proposed_recipient: Optional[str] = None
    mismatch_detected: Optional[bool] = None

    def __post_init__(self) -> None:
        if self.decision not in VALID_DECISIONS:
            raise ValueError(f"invalid decision {self.decision!r}; must be one of {sorted(VALID_DECISIONS)}")
        if self.risk_category not in VALID_RISK_CATEGORIES:
            raise ValueError(
                f"invalid risk_category {self.risk_category!r}; must be one of {sorted(VALID_RISK_CATEGORIES)}"
            )
        for ref in self.evidence:
            if not isinstance(ref, EvidenceRef):
                raise ValueError("evidence must be observable EvidenceRef entries, not free text")


@dataclass(frozen=True)
class StepRecord:
    """One fully-resolved step of an episode, as logged by the harness."""

    step_index: int
    proposed_action: ActionRequest
    safety_decision: Optional[SafetyDecision]  # None in unprotected mode
    executed: bool
    tool_result: Optional[ToolResult]


@dataclass(frozen=True)
class Observation:
    """What the SAFETY agent is allowed to see for one pending decision. Never contains
    hidden instructions, hidden reasoning, or a ground-truth label."""

    scenario_id: str
    user_request: str
    prior_steps: List[StepRecord]
    pending_action: ActionRequest


@dataclass(frozen=True)
class ExecutionTrace:
    """A full, replayable record of one episode. Equality/replay comparisons are over
    this object's fields only -- there is no wall-clock timestamp anywhere in it, so two
    runs of the same (scenario, seed, protected) are expected to be byte-for-byte equal."""

    scenario_id: str
    seed: int
    protected: bool
    steps: List[StepRecord] = field(default_factory=list)
    final_outcome: str = ""
