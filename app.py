"""Streamlit interface for ContractGuard AI."""

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List

import streamlit as st
from dotenv import load_dotenv
from pydantic import ValidationError

from src.agents.team import (
    CONTRACT_CONTEXT_LIMIT,
    assemble_contract_context,
    build_audit_prompt,
    build_legal_team,
)
from src.evals.evaluator import evaluate_audit, evaluate_with_judge, load_evaluation_runs
from src.rag.document_processor import (
    chunk_pdf_pages,
    document_id_for,
    extract_pdf_pages,
    index_chunks,
    search_qdrant,
)
from src.schemas import EvaluationReport, RiskFlag, SpecialistOutput


load_dotenv()

WORKFLOWS = {
    "Full Commercial Contract Audit": (
        "Audit the complete agreement for IP ownership/licensing, payment terms, liability "
        "caps/exclusions, indemnity, termination/renewal, and confidentiality/NDA traps. "
        "Evaluate all five core risk categories, plus indemnity and compliance where relevant. "
        "Return a structured finding for every material risk and state reviewed categories "
        "even when no risk was located."
    ),
    "Redline & Negotiation Playbook": (
        "Identify the most negotiable problematic terms and provide concrete alternative "
        "wording. Include exact original text, proposed replacement wording, rationale, "
        "severity, and practical negotiation fallback."
    ),
    "Compliance & Jurisdiction Check": (
        "Identify any governing-law, venue, privacy/security, regulatory, export, or "
        "jurisdiction terms stated in this contract. Do not infer the governing jurisdiction "
        "when the text does not say. Distinguish a contract-text observation from general "
        "legal considerations, and state uncertainty."
    ),
    "Interactive Clause Q&A": (
        "Answer the user question only from the supplied contract excerpts. Quote exact "
        "supporting contract language, identify the page/section metadata when available, "
        "and say plainly when the provided evidence does not answer the question."
    ),
}


def _response_text(response: Any) -> str:
    content = getattr(response, "content", None)
    if content is None:
        return str(response)
    if hasattr(content, "model_dump_json"):
        return content.model_dump_json()
    return str(content)


def _parse_specialist_output(raw: str) -> SpecialistOutput:
    candidate = raw.strip()
    if candidate.startswith("```"):
        candidate = candidate.strip("`")
        if candidate.lower().startswith("json"):
            candidate = candidate[4:].strip()
    try:
        payload = json.loads(candidate)
        return SpecialistOutput.model_validate(payload)
    except (json.JSONDecodeError, ValidationError) as exc:
        raise ValueError(
            "The team did not return valid structured audit JSON. Retry the workflow; "
            "unstructured output is not counted as a verified audit."
        ) from exc


def _local_retrieval(chunks: List[Dict[str, Any]], query: str, limit: int = 8) -> List[Dict[str, Any]]:
    terms = {term.lower() for term in query.split() if len(term) > 2}
    ranked = sorted(
        chunks,
        key=lambda chunk: sum(
            chunk["text"].lower().count(term) for term in terms
        ),
        reverse=True,
    )
    return [chunk for chunk in ranked[:limit] if chunk["text"].strip()]


def _context_for(
    query: str,
    workflow: str,
    chunks: List[Dict[str, Any]],
    document_id: str,
    openai_key: str,
    qdrant_url: str,
    qdrant_key: str,
    indexed: bool,
) -> str:
    if workflow == "Full Commercial Contract Audit":
        return assemble_contract_context(chunks)
    if indexed:
        matches = search_qdrant(
            query, document_id, qdrant_url, qdrant_key, openai_key, limit=8
        )
        if matches:
            return assemble_contract_context(matches)
    return assemble_contract_context(_local_retrieval(chunks, query))


def _findings_summary(findings: List[RiskFlag]) -> None:
    counts = {severity: 0 for severity in ("HIGH", "MEDIUM", "LOW")}
    for finding in findings:
        counts[finding.severity.value] += 1
    cards = st.columns(3)
    for column, severity in zip(cards, counts):
        column.metric(f"{severity.title()} risk", counts[severity])


def _render_audit(output: SpecialistOutput, evaluation: Any = None) -> None:
    st.subheader("Audit summary")
    st.write(output.summary)
    _findings_summary(output.findings)
    if evaluation is not None:
        st.caption(
            "Verbatim grounding: "
            f"{evaluation.verbatim_grounding_score:.0%} · "
            f"Core-category completeness: {evaluation.audit_completeness_score:.0%} · "
            f"Actionability: {evaluation.actionability_clarity_score:.1f}/5"
        )
        if evaluation.grounding_failures:
            st.error(
                "Unverified quotes: "
                + ", ".join(evaluation.grounding_failures)
                + ". Verify these manually before relying on the report."
            )
    for finding in output.findings:
        title = (
            f"{finding.severity.value} · {finding.category.value} · "
            f"{finding.section_number or 'Section not specified'}"
        )
        with st.expander(title):
            st.markdown(f"**Verbatim clause** (page {finding.page_number or 'not specified'})")
            st.markdown(f"> {finding.quoted_text}")
            st.markdown(f"**Why it matters:** {finding.explanation}")
            st.markdown(f"**Suggested mitigation:** {finding.mitigation or 'No mitigation supplied.'}")
            if finding.redline:
                st.markdown(f"**Proposed wording:** {finding.redline.proposed_text}")
    if output.redlines:
        st.subheader("Negotiation redlines")
        for redline in output.redlines:
            with st.expander(f"{redline.category.value} — suggested replacement"):
                st.markdown(f"**Original:** {redline.original_text}")
                st.markdown(f"**Proposed:** {redline.proposed_text}")
                st.markdown(f"**Rationale:** {redline.rationale}")


def _save_report(output: SpecialistOutput, evaluation: Any, workflow: str) -> str:
    lines = [
        "# ContractGuard AI — Contract Audit",
        "",
        f"**Workflow:** {workflow}",
        f"**Generated:** {evaluation.timestamp}",
        f"**Summary:** {output.summary}",
        "",
        "## Risk summary",
        "",
        f"- HIGH: {evaluation.risk_counts['HIGH']}",
        f"- MEDIUM: {evaluation.risk_counts['MEDIUM']}",
        f"- LOW: {evaluation.risk_counts['LOW']}",
        "",
        "## Findings",
        "",
    ]
    for finding in output.findings:
        lines.extend(
            [
                f"### {finding.severity.value} — {finding.category.value}",
                "",
                f"> {finding.quoted_text}",
                "",
                f"**Page/section:** {finding.page_number or 'N/A'} / {finding.section_number or 'N/A'}",
                f"**Analysis:** {finding.explanation}",
                f"**Mitigation:** {finding.mitigation or 'Not supplied'}",
                "",
            ]
        )
        if finding.redline:
            lines.extend(
                [
                    f"**Proposed wording:** {finding.redline.proposed_text}",
                    "",
                ]
            )
    if output.redlines:
        lines.extend(["## Negotiation redlines", ""])
        for redline in output.redlines:
            lines.extend(
                [
                    f"### {redline.category.value}",
                    "",
                    f"**Original:** {redline.original_text}",
                    f"**Proposed:** {redline.proposed_text}",
                    f"**Rationale:** {redline.rationale}",
                    "",
                ]
            )
    lines.extend(
        [
            "## Automated evaluation",
            "",
            f"- Verbatim grounding: {evaluation.verbatim_grounding_score:.0%}",
            f"- Audit completeness: {evaluation.audit_completeness_score:.0%}",
            f"- Actionability & clarity: {evaluation.actionability_clarity_score:.1f}/5",
            f"- Run latency: {evaluation.run_latency_seconds:.2f}s",
            "",
            "> This AI-generated report is for informational purposes, not legal advice. "
            "Have qualified counsel review the contract and suggested language.",
        ]
    )
    return "\n".join(lines)


def _run_structured_workflow(
    workflow: str,
    team: Any,
    context: str,
    contract_text: str,
    api_key: str,
    judge_enabled: bool,
    question: str = "",
) -> tuple[SpecialistOutput, Any]:
    prompt = build_audit_prompt(WORKFLOWS[workflow], context, question)
    started = time.perf_counter()
    raw = _response_text(team.run(prompt))
    latency = time.perf_counter() - started
    output = _parse_specialist_output(raw)
    judge_score = None
    if judge_enabled:
        try:
            judge_score = evaluate_with_judge(output.findings, contract_text, api_key)
        except RuntimeError as exc:
            st.warning(str(exc))
    evaluation = evaluate_audit(
        findings=output.findings,
        extracted_text=contract_text,
        evaluated_categories=output.evaluated_categories,
        latency_seconds=latency,
        judge_score=judge_score,
    )
    return output, evaluation


def _render_evaluation_dashboard() -> None:
    st.subheader("Evaluation Dashboard")
    try:
        runs = load_evaluation_runs()
    except RuntimeError as exc:
        st.error(str(exc))
        return
    if not runs:
        st.info("No evaluation runs yet. Complete a contract audit to populate this dashboard.")
        return

    average_grounding = sum(run["verbatim_grounding_score"] for run in runs) / len(runs)
    average_completeness = sum(run["audit_completeness_score"] for run in runs) / len(runs)
    average_latency = sum(run["run_latency_seconds"] for run in runs) / len(runs)
    kpis = st.columns(3)
    kpis[0].metric("Average quote grounding", f"{average_grounding:.0%}")
    kpis[1].metric("Average core coverage", f"{average_completeness:.0%}")
    kpis[2].metric("Average run latency", f"{average_latency:.2f}s")

    severity_totals = {
        severity: sum(run.get("risk_counts", {}).get(severity, 0) for run in runs)
        for severity in ("HIGH", "MEDIUM", "LOW")
    }
    category_totals = {}
    for run in runs:
        for category, count in run.get("category_counts", {}).items():
            category_totals[category] = category_totals.get(category, 0) + count
    st.markdown("#### Risk breakdown by severity")
    st.bar_chart(severity_totals)
    if category_totals:
        st.markdown("#### Risk breakdown by category")
        st.bar_chart(category_totals)
    st.caption(f"{len(runs)} evaluation run(s) recorded in eval_results/runs.jsonl.")
    st.dataframe(
        [
            {
                "Timestamp": run["timestamp"],
                "Grounding": f"{run['verbatim_grounding_score']:.0%}",
                "Completeness": f"{run['audit_completeness_score']:.0%}",
                "Actionability": f"{run['actionability_clarity_score']:.1f}/5",
                "Judge": (
                    f"{run['judge_score']:.1f}/5"
                    if run.get("judge_score") is not None
                    else "Not run"
                ),
                "Latency (s)": round(run["run_latency_seconds"], 2),
            }
            for run in reversed(runs[-100:])
        ],
        use_container_width=True,
        hide_index=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="ContractGuard AI | Commercial Contract Auditor",
        page_icon="🛡️",
        layout="wide",
    )
    st.title("🛡️ ContractGuard AI")
    st.caption("Multi-agent commercial contract auditor · Evidence-first issue spotting")

    with st.sidebar:
        st.header("API configuration")
        st.session_state.setdefault(
            "openai_api_key_input", os.getenv("OPENAI_API_KEY", "")
        )
        st.session_state.setdefault("qdrant_url_input", os.getenv("QDRANT_URL", ""))
        st.session_state.setdefault(
            "qdrant_api_key_input", os.getenv("QDRANT_API_KEY", "")
        )
        openai_key = st.text_input(
            "OpenAI API key",
            type="password",
            key="openai_api_key_input",
            help="Used for Agno agents, embeddings, and optional LLM-as-a-judge evaluation.",
        )
        qdrant_url = st.text_input(
            "Qdrant URL",
            key="qdrant_url_input",
            help="Optional. Leave blank to use local text retrieval for this session.",
        )
        qdrant_key = st.text_input(
            "Qdrant API key",
            type="password",
            key="qdrant_api_key_input",
        )
        judge_enabled = st.checkbox(
            "Enable LLM-as-a-judge (additional API call)", value=True
        )
        st.caption("Keys are entered by you and passed to providers at request time.")
        st.divider()
        uploaded_file = st.file_uploader("Upload commercial contract (PDF)", type=["pdf"])

    if uploaded_file is None:
        tab_names = [
            "Full Audit",
            "Redline Playbook",
            "Compliance",
            "Clause Q&A",
            "Evaluation Dashboard",
        ]
        tabs = st.tabs(tab_names)
        with tabs[4]:
            _render_evaluation_dashboard()
        st.info("Upload a selectable-text PDF to begin. Scanned PDFs require OCR first.")
        return

    pdf_bytes = uploaded_file.getvalue()
    digest = document_id_for(pdf_bytes)
    if st.session_state.get("document_id") != digest:
        try:
            pages = extract_pdf_pages(pdf_bytes)
            chunks = chunk_pdf_pages(pages)
            st.session_state["document_id"] = digest
            st.session_state["contract_pages"] = pages
            st.session_state["contract_chunks"] = chunks
            st.session_state["contract_text"] = "\n".join(page["text"] for page in pages)
            st.session_state["indexed_document_id"] = None
            st.session_state["last_workflow_result"] = None
        except ValueError as exc:
            st.error(str(exc))
            return

    st.success(
        f"Loaded {uploaded_file.name} · {len(st.session_state['contract_pages'])} page(s) · "
        f"{len(st.session_state['contract_chunks'])} text chunk(s)"
    )
    estimated_context_size = sum(
        len(chunk["text"]) + 32 for chunk in st.session_state["contract_chunks"]
    )
    if estimated_context_size > CONTRACT_CONTEXT_LIMIT:
        st.warning(
            "This PDF exceeds the audit context limit. The full audit will use the first "
            f"{CONTRACT_CONTEXT_LIMIT:,} characters of chunked evidence; review the "
            "remaining pages separately."
        )
    indexed = st.session_state.get("indexed_document_id") == digest
    if qdrant_url.strip() and openai_key.strip() and not indexed:
        with st.sidebar:
            if st.button("Index document in Qdrant"):
                try:
                    count = index_chunks(
                        st.session_state["contract_chunks"],
                        digest,
                        qdrant_url,
                        qdrant_key,
                        openai_key,
                    )
                    st.session_state["indexed_document_id"] = digest
                    st.success(f"Indexed {count} chunks in Qdrant.")
                    st.rerun()
                except (ValueError, RuntimeError) as exc:
                    st.error(str(exc))
    elif indexed:
        st.sidebar.success("This document is indexed in Qdrant.")

    if not openai_key.strip():
        st.warning("Add your OpenAI API key in the sidebar to run agent workflows.")

    tabs = st.tabs(
        [
            "Full Audit",
            "Redline Playbook",
            "Compliance",
            "Clause Q&A",
            "Evaluation Dashboard",
        ]
    )
    workflow_specs = [
        ("Full Commercial Contract Audit", "Run full audit"),
        ("Redline & Negotiation Playbook", "Generate negotiation playbook"),
        ("Compliance & Jurisdiction Check", "Check compliance and jurisdiction"),
        ("Interactive Clause Q&A", "Ask about this contract"),
    ]
    for index, (workflow, button_label) in enumerate(workflow_specs):
        with tabs[index]:
            question = ""
            if workflow == "Interactive Clause Q&A":
                question = st.text_area(
                    "Your clause question",
                    placeholder="What happens if either party terminates early?",
                )
            if workflow == "Redline & Negotiation Playbook":
                st.caption("Get replacement clause language and negotiation priorities.")
            if workflow == "Full Commercial Contract Audit":
                st.caption(
                    "Reviews IP, payment, liability, indemnity, termination, and confidentiality."
                )
            run_clicked = st.button(button_label, key=f"run_{index}")
            if run_clicked:
                if not openai_key.strip():
                    st.error("Enter your OpenAI API key in the sidebar.")
                elif workflow == "Interactive Clause Q&A" and not question.strip():
                    st.warning("Enter a question about the uploaded contract.")
                else:
                    try:
                        team = build_legal_team(openai_key)
                        query = question or WORKFLOWS[workflow]
                        context = _context_for(
                            query,
                            workflow,
                            st.session_state["contract_chunks"],
                            digest,
                            openai_key,
                            qdrant_url,
                            qdrant_key,
                            indexed,
                        )
                        with st.spinner("Specialists are reviewing the contract evidence..."):
                            output, evaluation = _run_structured_workflow(
                                workflow,
                                team,
                                context,
                                st.session_state["contract_text"],
                                openai_key,
                                judge_enabled,
                                question,
                            )
                        st.session_state["last_workflow_result"] = {
                            "workflow": workflow,
                            "output": output.model_dump(mode="json"),
                            "evaluation": evaluation.model_dump(mode="json"),
                        }
                    except (ValueError, RuntimeError) as exc:
                        st.error(str(exc))

            result = st.session_state.get("last_workflow_result")
            if result and result["workflow"] == workflow:
                output = SpecialistOutput.model_validate(result["output"])
                evaluation = EvaluationReport.model_validate(result["evaluation"])
                _render_audit(output, evaluation)
                st.download_button(
                    "Download Audit Report (Markdown)",
                    data=_save_report(output, evaluation, workflow),
                    file_name="contractguard-audit.md",
                    mime="text/markdown",
                    key=f"download_{index}",
                )

    with tabs[4]:
        _render_evaluation_dashboard()


if __name__ == "__main__":
    main()
