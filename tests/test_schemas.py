import pytest
from pydantic import ValidationError

from src.schemas import RiskFlag, RiskCategory, Severity


def test_risk_flag_requires_exact_quote_and_valid_severity():
    risk = RiskFlag(
        id="R1",
        category=RiskCategory.IP,
        severity=Severity.HIGH,
        quoted_text="All deliverables are assigned to Provider.",
        explanation="Ownership transfers without a license-back.",
        mitigation="Add a license-back for Provider's pre-existing materials.",
    )

    assert risk.severity is Severity.HIGH
    assert risk.quoted_text.startswith("All deliverables")


def test_risk_flag_rejects_empty_quote():
    with pytest.raises(ValidationError):
        RiskFlag(
            id="R1",
            category=RiskCategory.IP,
            severity=Severity.LOW,
            quoted_text="",
            explanation="Unsupported finding",
        )
