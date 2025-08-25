# Healthcare RAG with Safety, Evaluation & Ops (EN)

> **Goal**: Production‑like, bilingual (JP/EN) Retrieval‑Augmented Generation system tailored to healthcare use cases. Focus on: **quality (eval), safety (PII/OOS), observability (latency & cost), and clean ops (Docker/Poetry)**. Designed to map to roles at Ubie, Exawizards, Doctor Net, AI Medical Service, PFN, JMDC, Canon Medical, Fujifilm Healthcare, LPIXEL, AiRato.

---

## 1) Quick Start

**Requirements**

* Python **3.11**
* Poetry **≥ 1.8**
* (Optional) Postgres 15+ with **pgvector** extension (for prod‑like index)

```bash
# Create repo
mkdir rag-healthcare && cd rag-healthcare
git init

# Initialize Poetry
poetry init -n

# Runtime deps
poetry add fastapi uvicorn[standard] pydantic pydantic-settings python-dotenv \
           numpy pandas scikit-learn \
           sentence-transformers faiss-cpu chromadb \
           rank-bm25 regex \
           mlflow prometheus-client \
           httpx jinja2 \
           psycopg[binary] pgvector \
           tiktoken

# (Optional) use LangChain to expedite glue code
poetry add "langchain>=0.2"

# Dev deps
poetry add -G dev black ruff mypy pytest pytest-cov httpx pytest-asyncio types-requests
```

**Project layout**

```
rag-healthcare/
  ├─ app/                # FastAPI app
  │   ├─ api.py          # /search, /ask, /eval
  │   ├─ deps.py         # settings, clients
  │   └─ schemas.py      # request/response models
  ├─ pipelines/
  │   ├─ ingest.py       # pdf/html → raw text
  │   ├─ chunk.py        # section-aware chunking
  │   ├─ embed.py        # bge-m3 embedding
  │   ├─ index_faiss.py  # FAISS index (dev)
  │   └─ index_pg.py     # Postgres+pgvector (prod-like)
  ├─ retrieval/
  │   ├─ retriever.py    # BM25 + dense + RRF fusion
  │   └─ reranker.py     # bge-reranker (optional)
  ├─ generator/
  │   └─ answerer.py     # templated answer with citations
  ├─ safety/
  │   ├─ pii_redactor.py # PII redaction JP/EN
  │   ├─ policy_jp.md    # OOS policy (JP)
  │   └─ denylist.txt
  ├─ eval/
  │   ├─ qa_gold.jsonl   # 120 QA (60 JP / 60 EN)
  │   ├─ rag_eval.py     # metrics & batch eval
  │   └─ metrics.py
  ├─ configs/
  │   └─ settings.toml   # DB URL, thresholds, k values
  ├─ infra/
  │   ├─ Dockerfile
  │   ├─ docker-compose.yml
  │   └─ Makefile
  ├─ tests/
  │   ├─ test_retriever.py
  │   ├─ test_safety.py
  │   └─ test_api.py
  ├─ data/               # raw/processed (ignored by git)
  ├─ .env.example
  ├─ README.md (this file)
  ├─ DATASET_CARD.md
  └─ MODEL_CARD.md
```

**Run the API**

```bash
poetry run uvicorn app.api:app --reload --port 8000
```

**Makefile (snippet)**

```makefile
run:
	poetry run uvicorn app.api:app --host 0.0.0.0 --port 8000
fmt:
	poetry run ruff check --fix . && poetry run black .
test:
	poetry run pytest -q
```

---

## 2) Architecture (High Level)

```
[User Query JP/EN]
    │
    ▼
[Safety Pre-check: PII/OOS quick scan]
    │
    ├─ if OOS → Return safe guidance + policy link
    │
    ▼
[Retriever]
  ├─ Sparse (BM25)
  ├─ Dense (bge-m3 → FAISS/pgvector)
  └─ RRF fusion → top-K candidates
    │
    ▼ (optional)
[Reranker: bge-reranker] → top-10
    │
    ▼
[Answerer]
  ├─ Template (JP/EN)
  ├─ Extract & quote supporting spans
  └─ Safety post-filter + PII redaction
    │
    ▼
[Observability: MLflow + Prometheus]
```

**Why this design**

* Hybrid retrieval is robust for diverse medical texts (guidelines, SOPs, device manuals).
* Reranker improves precision with minimal latency hit.
* Safety guardrails (PII/OOS) and audit logs are expected in JP healthcare orgs.
* Metrics & Dockerized API = interview‑ready evidence.

---

## 3) Datasets & Dataset Card

Use **public, license‑friendly** sources only:

* EN: WHO/NIH clinical guidance, device manuals.
* JP: 厚生労働省 (MHLW) public pages, hospital FAQs.

**DATASET\_CARD.md**—include:

* Source URLs and licenses
* Preprocessing rules (JP/EN normalization, tables/figures handling)
* Sensitive content removal / anonymization
* Known biases and limitations

---

## 4) Ingestion & Chunking

**Key rules**

* Keep structural cues (H1/H2, tables, figures, references)
* Chunk size: \~800–1200 chars, 20–30% overlap
* Track `lang` ∈ {"jp","en"}, `section_title`, `source_url`, `doc_id`

**Example CLI**

```bash
poetry run python pipelines/ingest.py --src data/raw --out data/ingested.parquet
poetry run python pipelines/chunk.py  --in  data/ingested.parquet \
                                      --out data/chunks.parquet
```

---

## 5) Embeddings & Index

* **Embedding model**: `bge-m3` (strong JP/EN support)
* **Dev** index: FAISS for fast iteration
* **Prod-like** index: Postgres + pgvector

**Build index**

```bash
poetry run python pipelines/embed.py       --in data/chunks.parquet --out data/embeddings.parquet
poetry run python pipelines/index_faiss.py --emb data/embeddings.parquet --out index/faiss.idx
# or Postgres
export PGURL=postgresql://user:pass@localhost:5432/rag
poetry run python pipelines/index_pg.py    --emb data/embeddings.parquet --db $PGURL
```

**pgvector setup**

```sql
CREATE EXTENSION IF NOT EXISTS vector;
-- Example table
CREATE TABLE IF NOT EXISTS documents (
  id TEXT PRIMARY KEY,
  lang TEXT,
  section TEXT,
  url TEXT,
  content TEXT,
  embedding vector(1024)
);
CREATE INDEX IF NOT EXISTS idx_documents_embedding ON documents USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);
```

---

## 6) Retrieval & Reranking

**Hybrid Retrieval**

* BM25 (sparse) and dense cosine similarity
* **RRF (Reciprocal Rank Fusion)** to combine lists:
  $score(d) = Σ 1/(k + rank_i(d))$, use k = 60 by default

**Reranker (optional)**

* `bge-reranker` reorders top‑50 → top‑10 for precision boost

**Config knobs**

* `TOP_K_RETRIEVE=50`, `TOP_K_ANSWER=10`
* `RRF_K=60`
* `MIN_SIM_THRESHOLD=0.18` (OOS heuristic)

---

## 7) Safety: PII Redaction & OOS Policy

**PII types (JP/EN)**

* Emails, phone numbers (JP pattern), postal codes (JP), IDs that look like health insurance numbers
* Person names (heuristic: dictionary + context), hospital names (leave but mark)

**Redaction example**

* Replace with tags: `<EMAIL>`, `<PHONE>`, `<ID>`; keep **audit log** of counts per response.

**OOS (Out‑of‑Scope) policy**

* If top similarity < threshold or no supporting docs:

  * Return safe guidance in JP: short refusal + suggest relevant sections.
  * Always include links to source sections.

`safety/policy_jp.md` should include:

* 医療安全の観点からの回答方針
* AIの限界と情報の最終確認責任
* 緊急時の相談窓口（例: 救急）

---

## 8) Answer Generation

* Template per language (JP/EN) with:

  * **Direct answer** (≤ 6 lines)
  * **Cited snippets** (doc + section + score)
  * **References** list (URLs or doc ids)
  * **Safety note** (JP in clinical contexts)

* Post‑processing: in‑text citation markers like `[S1] [S2]`

---

## 9) Evaluation

**Gold set**: `eval/qa_gold.jsonl` (≥ 120 items; 60 JP / 60 EN)

**Retrieval metrics**

* `Recall@k`: fraction of queries with ≥1 gold doc in top‑k
* `MRR@k`: mean of 1/rank of the first relevant document (≤ k)

**Answer metrics**

* **Lexical F1** against gold answers (JP/EN tokenization)
* **Faithfulness**: proportion of answer sentences supported by retrieved spans (string‑overlap heuristic)
* **Consistency**: variance over 2 generation passes

**Targets**

* Recall\@5 **≥ 0.85**, MRR\@10 **≥ 0.60**
* Faithfulness **≥ 0.80**, F1 **≥ 0.60**
* P95 latency **< 900 ms**; cost/query **< ¥0.7** (estimate)

**Run eval**

```bash
poetry run python eval/rag_eval.py --qa eval/qa_gold.jsonl --index index/faiss.idx
```

---

## 10) API (FastAPI)

**Endpoints**

* `POST /search` → `{q, lang}` → top‑k chunks + scores
* `POST /ask`    → `{q, lang}` → answer + citations + safety flags
* `POST /eval/run` → run batch evaluation; log to **MLflow**

**Example request**

```json
{ "q": "胸痛のトリアージ手順は？", "lang": "jp" }
```

**Example response (shortened)**

```json
{
  "answer": "胸痛の初期評価では...",
  "citations": [{"doc_id": "mhlw-2021-acute-care", "section": "2.1", "score": 0.81}],
  "safety": {"pii_redacted": 1, "oos": false},
  "metrics": {"latency_ms": 420}
}
```

---

## 11) Observability (MLflow + Prometheus)

**MLflow**

* Track experiments: retrieval parameters, thresholds, eval results, cost estimates.

**Prometheus metrics (suggested names)**

* `rag_api_requests_total{endpoint}`
* `rag_api_latency_seconds{endpoint, quantile}`
* `rag_retrieval_hit_k_total{k}`
* `rag_answer_faithfulness`
* `rag_pii_redacted_total`
* `rag_cost_yen_per_query`

Expose a `/metrics` endpoint via `prometheus_client`.

---

## 12) Config & Environment

`.env.example`

```
# Storage
PGURL=postgresql://user:pass@localhost:5432/rag
INDEX_BACKEND=faiss   # faiss | pg

# Retrieval
TOP_K_RETRIEVE=50
TOP_K_ANSWER=10
RRF_K=60
MIN_SIM_THRESHOLD=0.18

# Models
EMBEDDING_MODEL=bge-m3
RERANKER_MODEL=bge-reranker-base
```

`configs/settings.toml`

```toml
[retrieval]
min_sim_threshold = 0.18
k_retrieve = 50
k_answer = 10
rrf_k = 60

[models]
embedding = "bge-m3"
reranker = "bge-reranker-base"

[index]
backend = "faiss"
pgurl = "postgresql://user:pass@localhost:5432/rag"
```

---

## 13) Docker

**Dockerfile**

```dockerfile
FROM python:3.11-slim
WORKDIR /app
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y build-essential && rm -rf /var/lib/apt/lists/*
RUN pip install poetry==1.8.3
COPY pyproject.toml poetry.lock* ./
RUN poetry config virtualenvs.create false \
 && poetry install --no-interaction --no-root
COPY . .
EXPOSE 8000
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
```

**docker-compose.yml (optional)**

```yaml
version: "3.9"
services:
  api:
    build: .
    ports: ["8000:8000"]
    env_file: .env
    depends_on: [db]
  db:
    image: postgres:15
    environment:
      POSTGRES_DB: rag
      POSTGRES_USER: user
      POSTGRES_PASSWORD: pass
    ports: ["5432:5432"]
```

---

## 14) Testing & Quality

**Unit tests**

* `test_retriever.py`: deterministic ranking, RRF combination
* `test_safety.py`: PII patterns JP/EN, OOS threshold pathways
* `test_api.py`: endpoints return 200 and schema‑valid payloads

**Linters**

* `ruff`, `black`, `mypy` as pre‑commit or CI

---

## 15) Minimal Code Stubs (copy & fill)

**app/schemas.py**

```python
from pydantic import BaseModel

class SearchRequest(BaseModel):
    q: str
    lang: str = "jp"  # "jp" | "en"

class SearchHit(BaseModel):
    doc_id: str
    section: str | None = None
    score: float
    snippet: str

class SearchResponse(BaseModel):
    hits: list[SearchHit]

class AskRequest(SearchRequest):
    pass

class AskResponse(BaseModel):
    answer: str
    citations: list[SearchHit]
    safety: dict
    metrics: dict
```

**app/api.py**

```python
from fastapi import FastAPI
from .schemas import SearchRequest, SearchResponse, AskRequest, AskResponse

app = FastAPI(title="Healthcare RAG")

@app.post("/search", response_model=SearchResponse)
async def search(req: SearchRequest):
    # TODO: call retriever
    return SearchResponse(hits=[])

@app.post("/ask", response_model=AskResponse)
async def ask(req: AskRequest):
    # TODO: safety → retrieval → (rerank) → answer → safety post
    return AskResponse(answer="", citations=[], safety={}, metrics={})

@app.get("/healthz")
async def healthz():
    return {"ok": True}
```

**safety/pii\_redactor.py**

```python
import re
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_JP = re.compile(r"(?:\+81|0)(?:\d[- ]?){9,10}")
POSTAL_JP = re.compile(r"\b\d{3}-\d{4}\b")

def redact(text: str) -> tuple[str, dict]:
    counts = {"email": 0, "phone": 0, "postal": 0}
    def sub_count(pat, repl, key, s):
        def _repl(m):
            counts[key] += 1
            return repl
        return pat.sub(_repl, s)
    out = text
    out = sub_count(EMAIL, "<EMAIL>", "email", out)
    out = sub_count(PHONE_JP, "<PHONE>", "phone", out)
    out = sub_count(POSTAL_JP, "<POSTAL>", "postal", out)
    return out, counts
```

**eval/metrics.py**

```python
from collections import defaultdict

def recall_at_k(golds: set[str], ranked: list[str], k: int = 5) -> float:
    return 1.0 if any(d in golds for d in ranked[:k]) else 0.0

def mrr_at_k(golds: set[str], ranked: list[str], k: int = 10) -> float:
    for i, d in enumerate(ranked[:k], start=1):
        if d in golds:
            return 1.0 / i
    return 0.0
```

---

## 16) Role Alignment Notes (for applications)

* **Ubie / Exawizards / PFN**: Emphasize eval rigor (Recall/MRR/F1/Faithfulness), safety policy, and latency/cost tracking.
* **Doctor Net / AI Medical Service**: Emphasize clean FastAPI interface, Dockerized deploy, citations, and PII handling.
* **JMDC**: Emphasize audit logs, governance, bilingual corpus; show Postgres+pgvector path.

ATS keywords: `RAG, Retrieval, bge-m3, bilingual JP/EN, BM25, FAISS, pgvector, RRF, reranker, evaluation, faithfulness, PII redaction, audit log, FastAPI, Docker, MLflow`.

---

## 17) Presenting in Interviews (1–2 minutes)

* "I built a bilingual healthcare RAG that meets concrete targets: **Recall\@5≥0.85**, **MRR\@10≥0.60**, **Faithfulness≥0.80**, while keeping **P95<900ms** and **<¥0.7/query**. It includes **PII redaction** and an **OOS policy** in Japanese, plus **MLflow/Prometheus** for observability. The corpus mixes EN/JP guidelines and device manuals, chunked with structure awareness. Retrieval is **BM25+dense** with **RRF** and optional **reranker**. Everything runs via **FastAPI** and **Docker**, with tests and a dataset card to document sources and licenses."

---

## 18) Roadmap (Short)

* Add bilingual Q/A generator + human review loop
* Add semantic answer evaluator (LLM‑as‑judge) 🡒 compare with heuristic
* Implement cost estimator per provider key
* Add RBAC & API key auth for `/ask`

---

## 19) License & Compliance

* Ensure dataset sources and licenses are recorded in **DATASET\_CARD.md**.
* No PHI. Provide clear anonymization steps if using any semi‑synthetic data.

---

## 20) Definition of Done (DoD)

* API endpoints functional with **Docker** build
* Eval report stored in **MLflow** (metrics above targets)
* Safety redaction & OOS behavior covered by tests
* README (this) complete; configs & `.env.example` provided
