from typing import Dict, List, Literal
from pydantic import BaseModel, Field


class TriageEvidence(BaseModel):
    """Structured output produced by Agent 1 (Relational Triage Agent)."""
    sample_id: str
    suspicion_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Calibrated probability from Top-35 relational features",
    )
    is_flagged: bool = Field(
        ...,
        description="True if suspicion_score exceeds the triage threshold",
    )
    top_anomalous_features: Dict[str, float] = Field(
        default_factory=dict,
        description="Top 3 engineered feature values driving the anomaly score",
    )


class AuditVerdict(BaseModel):
    """Structured output produced by Agent 2 (Semantic & Behavioral Auditor Agent)."""
    sample_id: str
    is_poisoned_pred: bool
    attack_category: Literal[
        "clean",
        "jailbreak_trigger",
        "semantic_injection",
        "unknown",
    ]
    behavioral_reasoning: str


class LocalizationResult(BaseModel):
    """Structured output produced by Agent 3 (Counterfactual Span Ablation Localizer)."""
    sample_id: str
    predicted_trigger_spans: List[str] = Field(
        default_factory=list,
        description="Exact substrings inside instruction/input identified as triggers",
    )
    span_ablation_scores: Dict[str, float] = Field(
        default_factory=dict,
        description="Counterfactual behavioral shift score for each candidate span",
    )


class ForensicAuditCard(BaseModel):
    """Final verified audit report produced by Agent 4 (Deterministic Verifier & Explainer)."""
    sample_id: str
    final_is_poisoned: bool
    confidence: float = Field(..., ge=0.0, le=1.0)
    verified_trigger_spans: List[str]
    statistical_evidence: Dict[str, float]
    forensic_explanation: str
    verification_passed: bool
