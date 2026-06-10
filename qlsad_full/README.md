# QlSAD — Libyan Geological Intelligence Platform

**QlSAD** is an enterprise geological intelligence and subsurface interpretation platform
engineered for Libyan geology, Sirte Basin workflows, and North African reservoir systems.

---

## Phase Status

| Phase | Description                            | Status      |
|-------|----------------------------------------|-------------|
| 1     | Core Architecture & Engineering Foundation | ✅ Complete |
| 2     | SharePoint & Enterprise Retrieval      | ✅ Complete |
| 3     | Libyan LAS & Petrophysics Engine       | ✅ Complete |
| 4     | AI Geological Intelligence System      | ✅ Complete |
| 5     | SEG-Y & Seismic Interpretation         | ✅ Complete |
| 6     | Performance, Async & Optimization      | ✅ Complete |
| 7     | Enterprise Geological Visualization    | ✅ Complete |
| 8     | Azure Cloud & Enterprise Deployment    | ✅ Complete |

---

## Architecture

```
qlsad/
├── backend/
│   ├── api/v1/          # FastAPI routes (all phases)
│   ├── config/          # Pydantic settings
│   ├── core/            # Logging, exceptions, middleware
│   ├── db/              # SQLAlchemy engine, sessions, migrations
│   ├── integrations/    # Azure auth, Graph API client
│   ├── models/          # ORM models (Well, Document, Seismic)
│   ├── schemas/         # Pydantic request/response schemas
│   ├── services/
│   │   ├── ai/          # Azure OpenAI client, embeddings, reasoning
│   │   ├── geology/     # Formation DB, reservoir, correlation
│   │   ├── las/         # LAS parser, normalizer, curves
│   │   ├── pdf/         # PDF extractor, classifier
│   │   ├── petrophysics/# Core calcs, carbonate, clastic, calibration
│   │   ├── rag/         # Chunker, pipeline
│   │   ├── seismic/     # SEG-Y parser, extractor, attributes, well-tie
│   │   ├── sharepoint/  # Retrieval, metadata, search
│   │   └── storage/     # Azure Blob Storage
│   └── workers/
│       ├── celery_app.py
│       ├── monitoring.py
│       └── tasks/       # LAS, seismic, PDF, RAG, export tasks
├── frontend/
│   ├── app.py           # Streamlit entry point
│   ├── components/      # LogTrackBuilder, SeismicViewer
│   └── pages/           # 10 Streamlit pages
├── tests/unit/          # 8 phase test suites
├── scripts/             # DB init, seed, deploy scripts
├── docker/              # Container entrypoints
├── .github/workflows/   # CI/CD pipelines
├── Dockerfile
├── docker-compose.yml
├── docker-compose.prod.yml
└── nginx.conf
```

---

## Quick Start

```bash
# 1. Copy and configure environment
cp .env.example .env

# 2. Start all services with Docker Compose
docker compose up -d

# 3. OR run locally:
pip install -r requirements.txt
python scripts/init_db.py
uvicorn backend.main:app --reload --port 8000
streamlit run frontend/app.py
```

---

## Technology Stack

| Layer        | Technology                          |
|--------------|-------------------------------------|
| Backend API  | FastAPI + Python 3.11+              |
| Frontend     | Streamlit                           |
| Database     | PostgreSQL 15 + pgvector            |
| Cache/Queue  | Redis 7                             |
| Workers      | Celery 5                            |
| AI           | Azure OpenAI (GPT-4o + embeddings)  |
| Storage      | Azure Blob Storage                  |
| Auth         | Azure AD (MSAL)                     |
| SharePoint   | Microsoft Graph API                 |
| CI/CD        | GitHub Actions → Azure Container Apps |
| Proxy        | Nginx                               |

---

## Geological Scope

- **Sirte Basin** — Primary carbonate reservoirs (Zelten, Beda, Waha, Dahra, Nubian)
- **Murzuq Basin** — Palaeozoic clastics (Mamuniyat, Akakus)
- **Ghadames Basin** — Silurian–Devonian clastics (Acacus, Tanezzuft)
- **Cyrenaica** — Carbonate structural geology
