# AI RAG Assistant — portfolio demo

Standalone educational prototype inspired by the private AI consultant project. Not a copy of the production code.

## Architecture

```mermaid
flowchart LR
  A[REST API] --> B[Documents: memory or PostgreSQL]
  A --> C[Chunk retrieval]
  B --> C
  C --> D[Optional LLM API]
  C --> E[Evidence response]
  D --> E
```

Lexical cosine similarity over token counts; optional PostgreSQL/pgvector semantic mode. Returns up to three evidence chunks with document IDs and character offsets. Without an API key, runs in retrieval-only mode.

## Run locally

```bash
pip install -r requirements.txt
uvicorn app:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/docs. POST /documents with id and text, then POST /ask with question. DELETE /documents/{doc_id} removes the document.

Docker: docker build -t rag-demo . && docker run --rm -p 127.0.0.1:8000:8000 rag-demo

Optional OpenAI-compatible provider: set LLM_API_KEY, LLM_BASE_URL (including API version path), LLM_MODEL in your environment. Retrieved text is sent to that provider. Use synthetic data only.

## Tests

`pytest -q`

## Limitations

Local single-user demo only: optional static bearer keys and PostgreSQL tenant-scoped storage, but no user accounts, database RLS, rate limiting or production security review. Prompt instructions do not guarantee resistance to injection. Sources are retrieved evidence, not verified citations. Do not expose publicly or upload personal data. Tests are included; execution status must be verified separately.

## PostgreSQL mode

Create a local .env (never commit it) with these variables. Replace all example passwords and keys with random values; use URL-safe database passwords.

```dotenv
DB_PASSWORD=replace_me
DATABASE_URL=postgresql://demo:replace_me@db:5432/rag
TENANT_KEYS='{"alpha":"replace_with_random_key_a","beta":"replace_with_random_key_b"}'
```

Run `docker compose up --build`. Supply Authorization: Bearer YOUR_WORKSPACE_KEY for document and ask endpoints. Each key maps to a separate workspace. Without DATABASE_URL the application uses memory; without keys it allows local anonymous use. This is application-level isolation, not a production authentication system.

Database integration has not yet been executed in this environment.

## Semantic retrieval

Set EMBEDDING_API_KEY, EMBEDDING_BASE_URL and EMBEDDING_MODEL in .env to enable semantic retrieval with PostgreSQL. The embedding endpoint must be OpenAI-compatible and return 1536-dimensional vectors. Re-upload existing documents when enabling semantic mode or changing models. The demo uses exact cosine distance and a fixed 0.3 similarity cutoff; no ANN index or retrieval evaluation yet. Document text is sent to the embedding provider. Use synthetic data only.

Semantic and database integration tests have not been executed. The application is a portfolio prototype, not production-ready.
