from src.evals.evaluator import evaluate_audit


def test_grounding_normalizes_pdf_line_breaks_and_counts_unverified_quotes(tmp_path):
    report = evaluate_audit(
        findings=[
            {
                "id": "R1",
                "category": "IP",
                "severity": "HIGH",
                "quoted_text": "Customer shall own all\nDeliverables.",
                "mitigation": "Replace the assignment with a limited license-back.",
            },
            {
                "id": "R2",
                "category": "Payment",
                "severity": "LOW",
                "quoted_text": "Payment is due in 7 days.",
                "mitigation": "Request net-30 payment terms.",
            },
        ],
        extracted_text="Customer shall own all Deliverables.\nInvoices are due in 30 days.",
        evaluated_categories=["IP", "Liability"],
        results_path=None,
    )

    assert report.verbatim_grounding_score == 0.5
    assert report.grounding_failures == ["R2"]
    assert report.risk_counts == {"HIGH": 1, "MEDIUM": 0, "LOW": 1}


def test_evaluator_scores_core_category_completeness_and_actionability():
    findings = [
        {
            "id": "R1",
            "category": "IP",
            "severity": "HIGH",
            "quoted_text": "Customer owns the deliverables.",
            "mitigation": "Negotiate a license-back for pre-existing technology.",
        }
    ]
    report = evaluate_audit(
        findings,
        "Customer owns the deliverables.",
        ["IP", "Liability", "Termination", "Payment", "Confidentiality"],
        results_path=None,
    )

    assert report.audit_completeness_score == 1.0
    assert report.actionability_clarity_score == 5.0
    assert report.verbatim_grounding_score == 1.0


def test_evaluation_is_appended_as_jsonl(tmp_path):
    output_path = tmp_path / "eval_results" / "runs.jsonl"
    evaluate_audit([], "Contract text", [], results_path=output_path)

    rows = output_path.read_text(encoding="utf-8").splitlines()
    assert len(rows) == 1
    assert '"verbatim_grounding_score":1.0' in rows[0]
