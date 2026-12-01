# ASHAA: project walkthrough

How the project is built and why, in the order the pieces were added. For setup and usage see `README.md`; for
deployment see `DEPLOY.md`.

## 1. Knowledge base (ingestion)

- **Sources** are listed in `config/sources.json` with a tier (1 = Indian, 2 = WHO/CDC/journal, 3 = MedlinePlus) and a
  dated licence review. Sources whose terms need written permission (MoHFW, IPC/NFI, NLEM, Vikaspedia) stay blocked
  (`license_reviewed: false`). Decisions are logged in `docs/license_notes.md`.
- **Fetching and parsing** (`src/ingestion/`): a polite fetcher (robots.txt respected, generic identity), PDF/HTML
  parsers that handle two-column layouts, bullet glyphs, tables and repeated page footers, and a section-aware chunker
  (800 characters, 100 overlap, never crossing a heading).
- **Ingestion scripts** (`scripts/ingest_docs.py`, `ingest_curated.py`): named documents only. A `--dose-filter` drops
  clinician-facing dosing chunks; curated rules ingest only chosen sections (for example diagnostic cut-offs but not
  treatment doses).
- **Vector store** (`src/vectorstore/qdrant_client.py`): Qdrant, collection `medical_knowledge_base` (about 7,100
  chunks, 1536-dim cosine). Point IDs are deterministic hashes, so re-ingesting never creates duplicates.

## 2. Retrieval (`src/retrieval/`)

1. Embed the question, take the 20 closest chunks from all sources.
2. **Rare-word candidates** add chunks containing uncommon terms (a food, a drug) that the top 20 can miss.
3. For "possible causes" questions, **query decomposition** adds two extra searches (other cause families, warning signs).
4. `gpt-4o` scores each chunk 0-10 for the question; chunks below 4 are dropped.
5. Rank by score plus an authority bonus (ICMR +2.0, WHO/CDC/journal +0.5) and keep the top 6.
6. Nothing scoring 4+ means the "not enough information in my sources" reply. If the reranker call fails, a tier-by-tier
   cascade takes over.

Why: measured on 87 judge-graded queries, reranking raised nDCG@6 from 0.61 to 0.90 and cut irrelevant chunks per query
from 1.8 to 0.6. Hybrid keyword search was tried and was worse, so it is not used. Details: `config/settings.yaml` and
`evaluation/retrieval_lab/results/`.

## 3. The agent graph (`src/agents/`)

`input_guard` -> `emergency_response` or the knowledge/lab path -> `output_guard` -> memory.

| Piece | Role |
|---|---|
| `input_guard.py` | `gpt-4o` emergency classifier, biased towards flagging; also sees the last three user messages |
| `emergency_response.py` | Fixed templates: general emergency (112 / 108) and a mental-health crisis message (KIRAN helpline). No model text |
| `router.py`, `graph.py` | Choose question, file or tool-confirmation; wire the LangGraph |
| `knowledge_agent_hitl.py` | Propose, confirm, execute as three nodes. LangGraph's `interrupt()` re-runs the whole node on resume, so the model call is kept out of the node that interrupts |
| `output_guard.py` | Deterministic: forces the fallback reply when data is insufficient, or when a confident answer cites nothing (calculator answers are exempt) |
| `memory.py`, `conversation_store.py` | Last exchanges per conversation in SQLite, private per visitor, 30-day expiry |
| `lab_agent.py` | Lab reports: validate, text layer or Tesseract OCR, local PII redaction, extraction, uncertain-value flags, explanation |

Tools (`src/tools/health_metrics.py`): BMR/TDEE, macro split, and body metrics (BMI with Asian cut-offs, body-fat
estimate, hydration target). Each one waits for Approve, Edit or Cancel.

PII redaction (`src/safety/pii_redaction.py`) runs on the machine before anything is sent to OpenAI: Presidio plus a
custom ABHA ID recognizer and a medical-term allowlist, with redaction applied word by word so a test value inside a
flagged span survives.

## 4. API, website and safety (`src/api/`, `website/`)

- **Backend** (`main.py`): defines the chat contract (answer, citations, lab values, proposed tool, thread id).
- **Security and budget** (`security.py`, `budget.py`): API key, per-visitor rate limits, upload checks (type, size,
  signature, page and pixel caps) and a dollar cap enforced before any model call, kept in a ledger that survives restarts.
- **Web gateway** (`web.py`): serves `website/index.html`, adds the API key server-side, exposes only the chat, health
  and conversation endpoints, and adds a per-IP limit and a visitor cookie.
- **Chainlit UI** (`src/ui/`, `public/`): an optional local chat UI, not part of the deployment.

## 5. Deployment

One `t4g.small` EC2 instance running Docker Compose (Qdrant, API, web gateway, Caddy for automatic HTTPS), a free
DuckDNS name kept current by `scripts/duckdns-update.sh`, a separate OpenAI project with a hard spend limit, and an AWS
budget. The runbook is `DEPLOY.md`.

## 6. Evaluation (`evaluation/`)

| Set | What it measures |
|---|---|
| `emergency_set/` | 469 synthetic, human-reviewed cases with a frozen test half. Test half: 128 of 129 emergencies flagged, 2 of 55 hard negatives flagged |
| `asha20/` | 19 end-to-end cases through the real router: deterministic validators plus an LLM judge (emergencies, lab OCR, unit mismatches, prompt injection, 3-turn memory). Latest summary: `summary_run10_guardfix.md` |
| `retrieval_lab/` | The 87-query retrieval experiments behind the reranker design (the lab's cache is not included; rerun to rebuild it) |
| `run_adversarial_eval.py`, `run_input_guard_eval.py` | Earlier, narrower checks of the guard and prompt injection |

Judged scores move by about 6 points between identical runs, so a case near the 75 pass line can flip without a code
change. The emergency cases were written by a model and reviewed by the project owner, not a clinician.

## 7. Tests (`tests/`)

Unit and API tests that need no network or model calls: API and security, budget, memory and conversation store,
router, emergency routing, output guard, reranker and retriever gates (mocked), parsers and ingestion, health metrics,
lab agent, web gateway. Tests marked `integration` call OpenAI and Qdrant for real. One reranker settings test is
known to fail since the tier-bonus change.

## Known limitations

- **OCR can drop a decimal point** in small print (for example "0.3 %" read as "03"). The model and the OCR agree on the
  wrong number, so the uncertain-value check does not catch it. Planned fix: enlarge small images about 2x before OCR and
  flag leading-zero integers.
- **Brand names of drugs** can be named from the model's general knowledge rather than the retrieved passages.
- **Single server:** rate limits and the SQLite history are per process; scaling out needs Redis and Postgres.
- **Knowledge base coverage:** a food or topic with no passage gets the "not in my sources" reply (for example iron in
  ragi, until a passage is added).
