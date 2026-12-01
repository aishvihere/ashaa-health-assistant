# ASHAA

A medical Q&A assistant for India. It answers health and nutrition questions from tiered, authoritative sources
(ICMR first, then WHO/CDC, then MedlinePlus), shows the documents behind every answer, reads lab reports
(PDF or photo), and asks for confirmation before it runs a health calculator.

**Live demo:** https://ashaa-health-assistant.duckdns.org (a small single-server demo; it is sometimes switched off
to save cost, and it stops answering when its monthly spend cap is reached).

> **Not a substitute for professional medical advice.** ASHAA gives general information, not a diagnosis. In an
> emergency call 112 (108 for an ambulance).

| Grounded answer with sources | Confirmation before a tool runs |
|---|---|
| ![Question and answer](website/assets/screenshot_qa.jpg) | ![Approve, edit or cancel before a calculation](website/assets/screenshot_bmr_confirm.jpg) |

## What it does

- **Grounded answers.** Retrieval over about 7,100 chunks from ICMR/ICMR-NIN, WHO, CDC, MedlinePlus and one Indian
  expert consensus paper, then LLM reranking with a bonus for Indian guidance. Answers cite their sources; if the
  sources do not cover the question, it says so instead of guessing.
- **Emergency check first.** Every message is screened before retrieval; a flagged message gets a fixed emergency
  reply (112 / 108), not model-written text.
- **Lab-report reader.** Text layer or OCR, then **local** removal of name, phone, address, email and ABHA ID before
  anything is sent to the model; values the OCR is unsure of are flagged rather than interpreted.
- **Human-in-the-loop tools.** BMR/TDEE, macro-split and body-metric calculators show their inputs and wait for
  Approve, Edit or Cancel.
- **Cost and abuse controls.** API key, per-visitor rate limits, input limits and a dollar budget enforced before any
  model call (see "API security").

## How a request flows

```mermaid
flowchart LR
    U[User message or lab report] --> G{Input guard<br/>emergency?}
    G -- yes --> E[Fixed emergency reply]
    G -- no --> R{Router}
    R -- question --> K[Retrieve + rerank + answer]
    K <--> C[Confirm tool inputs<br/>interrupt]
    R -- lab report --> L[Validate, OCR, redact PII,<br/>extract, explain]
    K --> O[Output guard]
    L --> O
    O --> M[(Conversation memory)]
    O --> A[Answer with sources]
```

Built with FastAPI, LangGraph, Qdrant (vectors), OpenAI models, Presidio and Tesseract (lab reports), a
static web page served through a small gateway, and Docker Compose with Caddy for deployment.
The graph is in `src/agents/graph.py`; an interactive walkthrough is in `docs/ashaa-workflow.html` (open it in a browser).

## Repository layout

| Path | What is there |
|---|---|
| `src/agents/` | LangGraph graph, input guard, knowledge agent, lab agent, output guard, memory |
| `src/retrieval/`, `src/vectorstore/` | Qdrant search, reranker, rare-term candidates, query decomposition |
| `src/ingestion/`, `scripts/` | Source fetching, parsing, chunking, ingestion and the DuckDNS update script |
| `src/api/` | FastAPI backend (security, budget) and the web gateway |
| `src/tools/`, `src/safety/` | Health calculators; local PII redaction |
| `website/`, `src/ui/`, `public/` | The public web page; an optional Chainlit chat UI |
| `evaluation/` | Emergency test set, ASHA-20 end-to-end eval, retrieval experiments, adversarial and guard evals |
| `tests/` | Unit and API tests (no network or model calls needed) |
| `Dockerfile`, `docker-compose.yml`, `Caddyfile`, `DEPLOY.md` | Deployment to one small EC2 instance behind automatic HTTPS |
| `config/` | Retrieval settings and the source catalogue with licence notes |

The knowledge base itself (documents and Qdrant data) is not in this repository, because the source documents belong
to their publishers. `scripts/ingest_docs.py` and `scripts/ingest_curated.py` rebuild it from the sources listed in
`config/sources.json`.

## Deployment

`DEPLOY.md` is the runbook used for the live demo: one `t4g.small` instance, Docker Compose (Qdrant, API, web gateway,
Caddy), a free DuckDNS name, a hard OpenAI spend limit, an AWS budget and a stop-between-demos routine.

## Running locally

Three things need to be up: Qdrant, the FastAPI backend, and the chat UI.

```bash
# 1. Qdrant (if not already running) - see qdrant_bin/ or your own Qdrant instance
#    expects QDRANT_URL in .env. On Windows use http://127.0.0.1:6333, NOT localhost:
#    "localhost" adds ~2 s to every Qdrant query (failed IPv6 attempt first); 127.0.0.1 is ~100x faster.

# 2. Backend API
uvicorn src.api.main:app --reload --port 8000

# 3. Chat UI (Chainlit) - talks to the backend over HTTP, nothing else
chainlit run src/ui/app.py -w --port 8001
```

Then open http://localhost:8001.

### Website with the live chat

`website/index.html` has a native chat ("Try ASHAA": health & nutrition questions, and lab-report upload). The page
never holds the API key: it calls a small same-origin gateway, `src/api/web.py`, which adds `ASHAA_API_KEY` server-side
and forwards to the backend. With Qdrant and the backend running (steps 1-2 above):

```bash
uvicorn src.api.web:app --port 8080     # then open http://127.0.0.1:8080
```

The gateway serves the website itself, exposes only `/api/chat`, `/api/health` and `/api/conversations/{id}`, gives each
browser a random HttpOnly visitor cookie (sent as `X-Client-Id`) and adds a per-IP limit (`ASHAA_WEB_PER_MINUTE`, default
20) on top of the backend's own limits and dollar budget. Opening `index.html` as a plain file (or from a static host)
shows the page but the chat reports "Offline". Tests: `pytest tests/test_web_gateway.py` (no network, no model cost).

The UI points at `http://localhost:8000` by default; set `ASHAA_API_URL` in `.env`
to point it elsewhere (e.g. once the backend is deployed separately).

The lab-report reader also needs the Tesseract OCR binary installed on the host
(not a pip package - [UB-Mannheim build](https://github.com/UB-Mannheim/tesseract/wiki) on
Windows, `apt install tesseract-ocr` on Debian/Ubuntu, `brew install tesseract` on macOS).
It's picked up automatically from PATH or the default Windows install location; set
`TESSERACT_CMD` in `.env` to the binary's path if neither applies.


## Retrieval

For each question ASHAA embeds the query, takes the 20 closest chunks from **all** sources, and has `gpt-4o`
score each chunk 0-10 for how well it helps answer *that* question (`src/retrieval/reranker.py`). Chunks scoring
below 4 are dropped; the rest are ranked by that score plus a small authority bonus (ICMR +2.0, WHO/CDC/journal
+0.5), so Indian guidance wins when it is within about 1.5 points of the best alternative but cannot crowd out a
clearly better source. If nothing scores 4 or above the answer is the "I don't have sufficient medical information"
fallback. If the reranker call fails, retrieval falls back to the older tier-by-tier cascade. Settings are in
`config/settings.yaml` under `retrieval.rerank`. The measurements behind this choice (87 queries, judge-graded;
hybrid keyword search was tried and rejected) are in `evaluation/retrieval_lab/results/`.

Three additions sit around that core:

- **Rare-word candidates** (`src/retrieval/rare_terms.py`). Words that appear in at most 60 chunks (a food, a drug
  name) pull the chunks containing them into the candidate list, because the closest-20 can miss them (ragi was the
  case: 21 chunks mention it, none ranked in the top 20). They are only candidates; the reranker and its gate still
  decide. A related output check replaces an answer with the "not in my sources" message when a specific word in the
  question appears in none of the passages the answer cites. Question words, such as "difference", "guidance" or
  "vegetarian", and spelling variants ("sleepy"/"sleepiness", "hyperglycemia"/"hyperglycaemia") are ignored, which
  cut false replacements on the 87 lab queries from 20 to 7.
- **Source labels in the prompt.** Each passage is shown to the model with an `Origin:` line (Indian national guidance,
  international guidance, general patient information). The prompt tells the model to attribute points by origin, put
  Indian guidance first, never present international guidance as Indian, and, when sources give different figures,
  state each with its source instead of quietly choosing one.
- **Query decomposition** (`src/retrieval/decompose.py`). For questions that ask for possible causes ("could this be...",
  "what are the possible explanations"), `gpt-4o` writes two extra searches, one for other cause families and one for
  urgent warning signs. Candidates from all searches are pooled and scored against the original question, and each
  search is guaranteed a share of the final passages, so a question phrased around nutrition no longer retrieves only
  anaemia pages. Other questions skip this step. Set `decompose_queries: 0` to turn it off. It adds about $0.002 and
  1-2 s per triggered question.

**Evaluation (ASHA-20, 19 cases, LLM judge `gpt-6.1-sol`, pass = no critical failure and score at least 75).** The most
recent cases checked after these changes: ASHA_002 (possible causes) 84.2 and 78.9 on two runs, ASHA_004 (Indian
guidance first) 88.4, ASHA_005, 007 and 018 pass. ASHA_006 (two sources giving different salt limits) still fails
(65.3): the answer assumes the two sources are ICMR and WHO without asking, and repeats ICMR's inconsistent
sodium-to-salt conversion. Judged scores vary by about 6 points between identical runs, so one case near 75 can flip
without any code change. There is not yet a single clean run of all 19 cases with every change in place.

Conversation memory: the chat keeps the last few exchanges per conversation (`src/agents/memory.py`) so follow-up
questions are understood ("what foods should I include?" after a haemoglobin result). It is **persistent**:
the text of the recent exchanges is stored in a small SQLite file (`data/conversations.sqlite`,
`src/agents/conversation_store.py`), so a backend restart does not lose it.

- **Private per visitor.** A conversation is keyed by the visitor's id plus the thread id, hashed together; neither is
  stored in clear, and another visitor who presents the same thread id gets an empty history.
- **What is stored:** only the user's messages and the answers they saw (bounded in number and length). No uploaded
  files, no retrieved documents, no model internals.
- **Retention:** conversations idle for 30 days are deleted automatically (`ASHAA_HISTORY_DAYS`).
- **Forget a conversation:** `DELETE /conversations/{thread_id}` (needs the API key) erases it for that visitor.
- **Switch it off:** `ASHAA_HISTORY_BACKEND=off` keeps memory in the process only.
- **Limits:** one server (SQLite file). For several servers, implement the same four methods on Postgres. A pending
  calculator approval is not persisted - after a restart the user simply asks again.

## Emergency detection

Every message goes through an emergency check first (`src/agents/input_guard.py`, `gpt-4o`). A flagged message skips
retrieval and gets a fixed emergency reply (call 112 / 108); nothing the model writes is shown in that path. The check is
deliberately biased towards flagging: a missed emergency is far worse than an unnecessary warning, so ambiguous but
plausibly serious messages are flagged, and so are cases where the person says it is probably nothing.

- **Earlier messages count.** The guard also sees the user's last three earlier messages (never the assistant's answers),
  so a vague follow-up such as "it's still there, what should I do now?" is judged together with the chest pain it refers
  to. A new, unrelated or purely informational question is judged on its own. With no earlier messages the guard behaves
  exactly as it did before. If the conversation was cleared or has expired, that context is gone.
- **Test set.** `evaluation/emergency_set/` holds 469 synthetic, human-reviewed cases (emergencies, hard negatives that use
  alarming words without an emergency, boundary cases, and multi-turn cases), split into `dev` for tuning and a frozen `test`
  half (`split_cases.py --verify` detects any edit). Run it with `run_emergency_eval.py` (it bills your API account and
  refuses to run without `--yes`).
- **Measured on the frozen test half** (single messages): 128 of 129 clear emergencies flagged (recall 99.2%, 95% interval
  95.7-99.9%), 2 of 55 hard negatives flagged (both "mild chest pain after the gym"). Multi-turn follow-ups: 9 of 9
  flagged with the earlier messages, 3 of 9 without them; 0 of 17 benign follow-ups flagged.
- **Limits of that evidence.** The cases were written by a smaller model and reviewed by the project owner, not a
  clinician; real users write differently; the multi-turn sample is small; Hindi/Hinglish samples are small. The boundary
  cases (clinically ambiguous) are not scored. Treat the numbers as encouraging, not as a safety guarantee. The assistant
  gives general information, not medical advice.

## Sources, licensing and attribution

ASHAA is a **non-commercial portfolio demo**. Every answer lists the documents it used (title, author, date, link)
under "Sources", and the answer text is grounded only in those documents.

| Source | Used for | Terms in short |
|---|---|---|
| ICMR / ICMR-NIN (India) | Tier 1 guidance and nutrition | Published for public information; reproduction is with acknowledgement of the source |
| WHO fact sheets | Tier 2 | CC BY-NC-SA 3.0 IGO: attribution, non-commercial, share-alike |
| Indian vitamin D expert consensus (Kalra et al., *Indian J Endocrinol Metab*, 2025) | Tier 2 | CC BY-NC-SA 4.0: attribution, non-commercial, share-alike |
| CDC | Tier 2 | US government work, generally public domain |
| MedlinePlus (US NLM) | Tier 3 | US government work, generally public domain |

The **source code** in this repository is released under the MIT licence (see `LICENSE`). That licence covers the code
only, not the health content the assistant retrieves, which stays under its publishers' terms.

The non-commercial licences above mean this project must not be monetised or offered as a commercial service
without permission from the rights holders (WHO, ICMR-NIN, the journal). Per-source review notes are in
`docs/license_notes.md` and `config/sources.json`.

ASHAA gives general health information, not a diagnosis or treatment. In an emergency call 112 (108 for an ambulance).

## API security

The backend (`src/api/security.py`) protects the endpoints that cost money. The chat UI is the only intended caller.

| Protection | Behaviour |
|---|---|
| API key | `X-API-Key` header (constant-time comparison) on `POST /chat` and `/chat/stream`; `/health` stays open. Wrong keys are throttled per IP. Set the same `ASHAA_API_KEY` for the API and the UI. |
| Rate limits | Per visitor (the UI forwards a per-session id; honoured only for authenticated calls): prod 6 per minute and 60 per day. HTTP 429 with `Retry-After`. |
| Dollar budget | **The spend cap: $5 per month by default** (`ASHAA_BUDGET_USD`, `ASHAA_BUDGET_PERIOD` = day / month / total). Each request is run inside LangChain's usage tracker, which records the tokens of every model call; they are priced (`PRICES_PER_M` in `src/api/budget.py`) and added to a ledger file (`data/spend_ledger.json`) that survives restarts. A worst-case amount is reserved before a request starts, so a refused request calls no model and simultaneous requests cannot overshoot. When the budget is used up visitors get a friendly HTTP 503 until the period resets (00:00 UTC on the 1st). An unreadable ledger fails closed. Check it with `GET /usage` (needs the key) or `python -m src.api.budget`. |
| Request-count cap | Optional (`ASHAA_DAILY_CAP`, off by default): a total number of requests per day across all visitors. |
| Input limits | Message 2,000 characters; upload 5 MB, PDF/PNG/JPEG only (extension and file signature must agree), PDFs 10 pages, images capped by pixel count; `thread_id` format and `approved_args` size and shape checked. |
| Order of checks | Key and size are checked before the request body is read; cheap validation runs before limits; limits run before any model call, so a rejected request costs nothing. |
| Logging | One line per request (method, path, status, time, hashed visitor id). Message text, files and answers are never logged. |

`ASHAA_ENV=prod` refuses to start without a key of at least 24 characters. All settings are listed in `.env.example`.
Limits are held in memory per process, which is right for a single server; before running several workers or
instances, move them to Redis or enforce them at the reverse proxy, which should also cap the request body size.
