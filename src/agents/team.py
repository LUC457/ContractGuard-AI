"""Commercial-contract specialist agents and grounded audit prompt helpers."""

from typing import Any, Dict, Iterable, List


CORE_RISK_CATEGORIES = ["IP", "Liability", "Termination", "Payment", "Confidentiality"]
CONTRACT_CONTEXT_LIMIT = 100000

GROUNDING_RULES = """
You are an issue-spotting assistant, not a lawyer and not a substitute for legal advice.
Use only the supplied contract evidence for statements about its terms. Do not invent
clauses, page numbers, legal requirements, or jurisdictions. Every identified risk must
include a verbatim quote copied exactly from the provided contract text and a severity
of HIGH, MEDIUM, or LOW. If evidence for a category is absent, state that it was reviewed
but no matching clause was located; do not manufacture a quote. Separate legal research
from contract facts and label uncertainty. Return only valid JSON with this shape:
{"specialist":"Team Lead","summary":"...","evaluated_categories":["IP"],
"findings":[{"id":"R1","category":"IP","severity":"HIGH","quoted_text":"exact source quote",
"page_number":1,"section_number":"2.1","explanation":"...","mitigation":"..."}],
"redlines":[{"category":"IP","original_text":"exact original clause",
"proposed_text":"replacement wording","rationale":"..."}]}
Supported categories: IP, Liability, Termination, Payment, Confidentiality, Indemnity,
Compliance, Other. Each finding requires an exact quoted_text and a concrete mitigation.
Include all five core categories in evaluated_categories for a full audit.
"""

AGENT_ROLES = {
    "Legal Researcher": (
        "Research specialist for commercial and technology contracts. Distinguish "
        "general legal context from facts supported by the uploaded contract; cite "
        "reliable legal sources when making external legal claims."
    ),
    "Contract Analyst": (
        "Commercial and technology contract analyst. Find exact clauses, obligations, "
        "ambiguities, and asymmetric terms; cite verbatim evidence and severity."
    ),
    "Legal Strategist": (
        "Negotiation strategist. Prioritize commercial impact and provide practical "
        "mitigations and balanced fallback positions."
    ),
}


def build_legal_team(openai_api_key: str) -> Any:
    """Build the three specialist Agno agents coordinated by the Team Lead."""
    if not openai_api_key.strip():
        raise ValueError("Enter an OpenAI API key before starting an audit.")
    try:
        from agno.agent import Agent
        from agno.models.openai import OpenAIChat
        from agno.tools.duckduckgo import DuckDuckGoTools
        from agno.team import Team

        members = [
            Agent(
                name=name,
                role=role,
                model=OpenAIChat(id="gpt-4o", api_key=openai_api_key),
                tools=[DuckDuckGoTools()] if name == "Legal Researcher" else [],
                instructions=[GROUNDING_RULES],
                markdown=False,
            )
            for name, role in AGENT_ROLES.items()
        ]
        return Team(
            name="Team Lead",
            model=OpenAIChat(id="gpt-4o", api_key=openai_api_key),
            members=members,
            instructions=[
                GROUNDING_RULES,
                "Coordinate the specialist findings, resolve contradictions conservatively, "
                "and return one valid JSON SpecialistOutput object.",
            ],
            markdown=False,
        )
    except Exception as exc:
        raise RuntimeError(
            "Could not initialize the Agno team. Check that Agno and OpenAI dependencies "
            "are installed and the API key is valid."
        ) from exc


def assemble_contract_context(
    chunks: Iterable[Dict[str, Any]], max_chars: int = CONTRACT_CONTEXT_LIMIT
) -> str:
    """Format source snippets with page/section labels within the model context budget."""
    blocks: List[str] = []
    used = 0
    for chunk in chunks:
        label = f"[Page {chunk.get('page_number', '?')}"
        if chunk.get("section_number"):
            label += f", Section {chunk['section_number']}"
        block = f"{label}]\n{chunk.get('text', '')}\n"
        remaining = max_chars - used
        if remaining <= 0:
            break
        blocks.append(block[:remaining])
        used += len(block)
    return "\n".join(blocks)


def build_audit_prompt(task: str, contract_context: str, question: str = "") -> str:
    """Wrap each workflow request with the shared evidence and output constraints."""
    return (
        f"{GROUNDING_RULES}\n\nTASK:\n{task}\n"
        + (f"\nUSER QUESTION:\n{question}\n" if question else "")
        + "\nCONTRACT EVIDENCE (page and section labels are extraction metadata):\n"
        + contract_context
    )
