"""Typed contracts shared by auditing agents, the UI, and evaluations."""

from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field


class RiskCategory(str, Enum):
    IP = "IP"
    LIABILITY = "Liability"
    TERMINATION = "Termination"
    PAYMENT = "Payment"
    CONFIDENTIALITY = "Confidentiality"
    INDEMNITY = "Indemnity"
    COMPLIANCE = "Compliance"
    OTHER = "Other"


class Severity(str, Enum):
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class ContractClause(BaseModel):
    category: RiskCategory
    quoted_text: str = Field(min_length=1, description="Exact verbatim contract text")
    page_number: Optional[int] = Field(default=None, ge=1)
    section_number: Optional[str] = None
    summary: str


class RedlineSuggestion(BaseModel):
    category: RiskCategory
    original_text: str = Field(min_length=1)
    proposed_text: str = Field(min_length=1)
    rationale: str


class RiskFlag(BaseModel):
    id: str
    category: RiskCategory
    severity: Severity
    quoted_text: str = Field(min_length=1, description="Exact verbatim quote from the uploaded contract")
    page_number: Optional[int] = Field(default=None, ge=1)
    section_number: Optional[str] = None
    explanation: str
    mitigation: str = ""
    redline: Optional[RedlineSuggestion] = None


class SpecialistOutput(BaseModel):
    specialist: str
    summary: str
    findings: List[RiskFlag] = Field(default_factory=list)
    evaluated_categories: List[RiskCategory] = Field(default_factory=list)
    redlines: List[RedlineSuggestion] = Field(default_factory=list)


class EvaluationReport(BaseModel):
    timestamp: str
    verbatim_grounding_score: float = Field(ge=0.0, le=1.0)
    audit_completeness_score: float = Field(ge=0.0, le=1.0)
    actionability_clarity_score: float = Field(ge=1.0, le=5.0)
    judge_score: Optional[float] = Field(default=None, ge=1.0, le=5.0)
    run_latency_seconds: float = Field(ge=0.0)
    risk_counts: dict[str, int]
    category_counts: dict[str, int]
    grounding_failures: List[str] = Field(default_factory=list)
    evaluated_categories: List[str] = Field(default_factory=list)
