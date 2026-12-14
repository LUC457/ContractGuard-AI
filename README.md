# ContractGuard AI — Multi-Agent Commercial Contract Auditor

ContractGuard AI is a Streamlit portfolio application for evidence-first review of
commercial and technology agreements. Three Agno specialists (Legal Researcher,
Contract Analyst, and Legal Strategist) collaborate under a Team Lead. The application
requires every reported risk to include a verbatim contract quote and a `HIGH`,
`MEDIUM`, or `LOW` severity. Automated checks compare those quotes to extracted PDF
text before surfacing a report.

> **Not legal advice:** This project is an issue-spotting and negotiation aid, not a
> substitute for advice from qualified counsel. AI output can be incomplete or wrong;
> independently verify every quote, interpretation, and proposed clause.

## Features

- **Full Commercial Contract Audit:** reviews intellectual property, payment, liability,
  indemnity, termination/renewal, and confidentiality/NDA terms.
- **Redline & Negotiation Playbook:** identifies risky language and requests concrete
  replacement wording and negotiation options.
- **Compliance & Jurisdiction Check:** surfaces jurisdiction, venue, privacy/security,
  and regulatory terms without presenting unsupported assumptions as facts.
- **Interactive Clause Q&A:** answers questions from the uploaded agreement's excerpts.
- **Evidence-aware PDF processing:** extracts selectable text, retains page and detected
  section metadata, and creates overlapping chunks.
- **Optional Qdrant RAG:** creates OpenAI embeddings and indexes chunks in Qdrant. Search
  results are filtered to the uploaded document. Without Qdrant, this session uses local
  keyword-ranked chunks; no vector credentials are required to try the app.
- **Evaluation Dashboard:** records a deterministic verbatim grounding score, coverage of
  five core risk categories, actionability/clarity score, optional LLM judge score, risk
  counts, and workflow latency in `eval_results/runs.jsonl`.
- **Markdown audit export** with risk summary, findings, mitigations, and evaluation scores.

## System architecture

```text
Streamlit UI (app.py)
  ├─ PDF upload ──> PDF extraction + page/section-aware chunks
  │                   ├─ local keyword retrieval (always available)
  │                   └─ OpenAI embeddings ──> Qdrant (optional, document-scoped)
  ├─ Grounded evidence prompt ──> Agno Team Lead
  │                                ├─ Legal Researcher
  │                                ├─ Contract Analyst
  │                                └─ Legal Strategist
  ├─ Pydantic SpecialistOutput / RiskFlag validation
  └─ Evaluator ──> grounding + completeness + actionability + optional LLM judge
                    └─ JSONL run history ──> Evaluation Dashboard
```

### Package map

- `app.py` — Streamlit workflows, user-supplied credentials, report display and export.
- `src/schemas.py` — typed contract clauses, risk flags, redlines, specialist output, and
  evaluation reports.
- `src/rag/document_processor.py` — PDF extraction, chunking, Qdrant indexing and retrieval.
- `src/agents/team.py` — specialist definitions, Team Lead, grounding instructions, prompts.
- `src/evals/evaluator.py` — deterministic evaluation, optional OpenAI judge, JSONL history.
- `tests/` — schema and evaluation tests.

## Requirements and setup

Python 3.10 or newer is recommended.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### API credentials

Enter credentials in the Streamlit sidebar. The app does not bundle or hardcode API keys.
OpenAI is needed for agent workflows and embeddings; Qdrant is optional. A Qdrant URL can
point to a local instance or Qdrant Cloud. The Qdrant API key is optional for local
instances that do not require authentication.

Optionally create a local `.env` file to pre-fill the sidebar:

```dotenv
OPENAI_API_KEY=your-own-openai-key
QDRANT_URL=https://your-cluster.example.com
QDRANT_API_KEY=your-own-qdrant-key
```

Keep `.env` private; it is excluded by `.gitignore`. Environment values are only defaults
for the UI and are passed to provider clients at request time.

### Launch

```powershell
streamlit run app.py
```

Upload a selectable-text PDF, then choose a workflow tab. For vector retrieval, supply the
OpenAI and Qdrant configuration and select **Index document in Qdrant** in the sidebar.
Without indexing, evidence is retrieved from the in-session extracted chunks. Scanned PDFs
must be OCR-processed before upload. Full audits include the extracted contract chunks up
to a 100,000-character model-context budget; the UI warns when a document exceeds that
budget so remaining pages can be reviewed separately.

The **Enable LLM-as-a-judge** option makes an additional OpenAI API call to score clarity
and actionability. Disable it to run only the deterministic checks.

## Evaluation methodology

Every structured workflow run is recorded to `eval_results/runs.jsonl`:

1. **Verbatim grounding (deterministic):** whitespace-normalized quoted text is checked as
   a case-sensitive substring of extracted PDF text. Unmatched quotes are listed as
   grounding failures and the score is the matched-quote fraction. This does not verify
   whether an interpretation is legally correct.
2. **Audit completeness (deterministic):** the fraction of these explicitly evaluated
   categories: IP, Liability, Termination, Payment, and Confidentiality. The evaluator
   counts a category stated as reviewed even when no risk was located.
3. **Actionability & clarity (deterministic, 1–5):** checks whether every finding includes
   mitigation or replacement wording. Concrete, sufficiently detailed actions receive a
   higher score; empty or vague actions receive a lower score.
4. **LLM-as-a-judge (optional, 1–5):** an OpenAI judge separately rates whether findings
   are clear and have practical mitigations. The dashboard keeps this score separate from
   deterministic metrics.

Dashboard risk totals aggregate findings across all recorded runs and therefore count
repeated findings again. Remove the generated `eval_results/` directory to clear local
history.

## Run tests

```powershell
python -m pytest -q
```

## License

MIT. See [LICENSE](LICENSE).
