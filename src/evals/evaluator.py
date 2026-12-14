"""Auditable scoring for evidence grounding, category coverage, and actionability."""

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Union

from src.schemas import EvaluationReport, RiskCategory, RiskFlag, Severity


CORE_RISK_CATEGORIES = ("IP", "Liability", "Termination", "Payment", "Confidentiality")
DEFAULT_RESULTS_PATH = Path(__file__).resolve().parents[2] / "eval_results" / "runs.jsonl"


def _normalize_whitespace(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def _risk_value(risk: Union[RiskFlag, dict], field: str, default: str = "") -> str:
    value = risk.get(field, default) if isinstance(risk, dict) else getattr(risk, field, default)
    return value.value if hasattr(value, "value") else str(value or default)


def _actionability_score(risk: Union[RiskFlag, dict]) -> float:
    mitigation = _risk_value(risk, "mitigation").strip()
    redline = risk.get("redline") if isinstance(risk, dict) else getattr(risk, "redline", None)
    replacement = ""
    if isinstance(redline, dict):
        replacement = str(redline.get("proposed_text", "")).strip()
    elif redline is not None:
        replacement = str(getattr(redline, "proposed_text", "")).strip()
    actionable_text = mitigation if len(mitigation) >= len(replacement) else replacement
    if len(actionable_text) >= 40 and re.search(
        r"\b(negotiat|revise|replace|limit|cap|require|add|remove|clarif|request|specif|set|define|include)\w*",
        actionable_text,
        flags=re.IGNORECASE,
    ):
        return 5.0
    if len(actionable_text) >= 20:
        return 3.0
    return 1.0


def evaluate_audit(
    findings: Sequence[Union[RiskFlag, dict]],
    extracted_text: str,
    evaluated_categories: Iterable[Union[RiskCategory, str]],
    latency_seconds: float = 0.0,
    judge_score: Optional[float] = None,
    results_path: Optional[Path] = DEFAULT_RESULTS_PATH,
) -> EvaluationReport:
    """Score each finding against source text and optionally append one JSONL run."""
    normalized_source = _normalize_whitespace(extracted_text)
    failures: List[str] = []
    for index, finding in enumerate(findings, start=1):
        quote = _risk_value(finding, "quoted_text").strip()
        if not quote or _normalize_whitespace(quote) not in normalized_source:
            risk_id = _risk_value(finding, "id", f"risk-{index}")
            failures.append(risk_id)
    grounding = 1.0 if not findings else (len(findings) - len(failures)) / len(findings)

    categories = {
        item.value if isinstance(item, RiskCategory) else str(item)
        for item in evaluated_categories
    }
    categories.update(_risk_value(finding, "category") for finding in findings)
    categories.intersection_update(CORE_RISK_CATEGORIES)
    completeness = len(categories) / len(CORE_RISK_CATEGORIES)

    actionability = (
        sum(_actionability_score(finding) for finding in findings) / len(findings)
        if findings
        else 5.0
    )
    risk_counts = {severity.value: 0 for severity in Severity}
    category_counts = {}
    for finding in findings:
        severity = _risk_value(finding, "severity")
        if severity in risk_counts:
            risk_counts[severity] += 1
        category = _risk_value(finding, "category")
        category_counts[category] = category_counts.get(category, 0) + 1

    report = EvaluationReport(
        timestamp=datetime.now(timezone.utc).isoformat(),
        verbatim_grounding_score=grounding,
        audit_completeness_score=completeness,
        actionability_clarity_score=actionability,
        judge_score=judge_score,
        run_latency_seconds=max(0.0, float(latency_seconds)),
        risk_counts=risk_counts,
        category_counts=category_counts,
        grounding_failures=failures,
        evaluated_categories=sorted(categories),
    )
    if results_path is not None:
        try:
            results_path.parent.mkdir(parents=True, exist_ok=True)
            with results_path.open("a", encoding="utf-8") as results_file:
                results_file.write(report.model_dump_json() + "\n")
        except OSError as exc:
            raise RuntimeError(f"Could not write evaluation results to {results_path}.") from exc
    return report


def evaluate_with_judge(
    findings: Sequence[Union[RiskFlag, dict]],
    extracted_text: str,
    openai_api_key: str,
) -> float:
    """Use a separate OpenAI judge to rate actionability/clarity from 1 to 5."""
    try:
        from openai import OpenAI

        client = OpenAI(api_key=openai_api_key)
        compact_findings = [
            {
                "category": _risk_value(item, "category"),
                "severity": _risk_value(item, "severity"),
                "quoted_text": _risk_value(item, "quoted_text"),
                "explanation": _risk_value(item, "explanation"),
                "mitigation": _risk_value(item, "mitigation"),
            }
            for item in findings
        ]
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Evaluate whether each contract risk is clearly explained and has "
                        "a concrete, practical mitigation. Return JSON with an integer "
                        '"score" from 1 to 5 and a short "rationale". Do not score legal correctness.'
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "contract_excerpt": extracted_text[:12000],
                            "findings": compact_findings,
                        }
                    ),
                },
            ],
        )
        payload = json.loads(response.choices[0].message.content or "{}")
        score = float(payload["score"])
        if not 1.0 <= score <= 5.0:
            raise ValueError("Judge score must be between 1 and 5.")
        return score
    except Exception as exc:
        raise RuntimeError(
            "The LLM evaluation judge failed. The deterministic evaluation can still be used."
        ) from exc


def load_evaluation_runs(results_path: Path = DEFAULT_RESULTS_PATH) -> List[dict]:
    """Load valid JSONL evaluation rows, reporting malformed files explicitly."""
    if not results_path.exists():
        return []
    try:
        with results_path.open("r", encoding="utf-8") as results_file:
            return [json.loads(line) for line in results_file if line.strip()]
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Could not read evaluation results from {results_path}.") from exc
