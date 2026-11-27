# AI RAG Assistant — portfolio demo

Standalone educational prototype inspired by the private AI consultant project. Not a copy of the production code.

## Architecture

```mermaid
flowchart LR
  A[REST API] --> B[In-memory documents]
  A --> C[Chunk retrieval]
  B --> C
  C --> D[Optional LLM API]
  C --> E[Evidence response]
  D --> E
```

Lexical cosine similarity over token counts; no vector database or semantic embeddings. Returns up to three evidence chunks with document IDs and character offsets. Without an API key, runs in retrieval-only mode.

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

Local single-user demo only: no authentication, persistent storage, tenant isolation, semantic embeddings, rate limiting or production security review. Prompt instructions do not guarantee resistance to injection. Sources are retrieved evidence, not verified citations. Do not expose publicly or upload personal data. Tests are included; execution status must be verified separately.
