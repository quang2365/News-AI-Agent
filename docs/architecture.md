# Architecture

The application is organized as a Python `src` layout. Install it with `uv sync` and run the `news-ai-agent` console command.

## Two independent paths

### Ingestion path

`sources.py` reads an RSS feed and converts each article into a LangChain `Document`. `ingest.py` chunks the documents, creates embeddings, and writes them directly to Supabase through PGVector. Run this path with `uv run news-ai-agent-ingest`.

```text
RSS/API → collector → Document → chunker → embedding → Supabase/PGVector
```

### Retrieval path

`main.py` calls `retrieve.py`. That module queries the vector store from `storage.py`, formats retrieved documents, and sends the prompt to the configured chat model.

```text
Question → PGVector similarity search → context → LLM → answer
```

## Document ingestion building blocks

`ingest.py` owns chunking and indexing in one place. Sample input files live under `data/sample_documents/`, outside the installable Python package. The previous split modules are retained under `legacy/` during migration and are not imported.

## Configuration and data

`config.py` reads settings from environment variables and the repository-root `.env` file. Keep credentials in `.env`; `.env.example` documents the expected names. The sample documents are local development inputs and are not automatically ingested by the current entry point.
