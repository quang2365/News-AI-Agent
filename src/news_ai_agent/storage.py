"""Supabase/Postgres article and vector storage."""
from datetime import datetime
from sqlalchemy import text
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_postgres import PGVector
from news_ai_agent.config import get_settings
from news_ai_agent.utils import get_engine
from news_ai_agent.monitoring import get_logger,get_metrics_collector
from uuid import UUID

logger = get_logger()
settings = get_settings()
metrics_collector = get_metrics_collector()
def save_articles(docs: list[Document]) -> tuple[int, int]:
    """Save accepted articles and index newly inserted articles."""

    count_saved = 0
    count_unsaved = 0
    new_documents = []
    engine = get_engine()

    try:
        for doc in docs:
            metadata = doc.metadata

            try:
                required = ("url", "title", "source", "published_at")
                if not all(metadata.get(key) for key in required):
                    raise ValueError("Required article metadata is missing")

                with engine.begin() as connection:
                    result = connection.execute(
                        text("""
                            INSERT INTO articles
                                (url, title, source, content, published_at)
                            VALUES
                                (:url, :title, :source, :content, :published_at)
                            ON CONFLICT (url) DO NOTHING
                            RETURNING id
                        """),
                        {
                            "url": metadata["url"],
                            "title": metadata["title"],
                            "source": metadata["source"],
                            "content": doc.page_content,
                            "published_at": _parse_date(
                                metadata["published_at"]
                            ),
                        },
                    )
                    article_id = result.scalar_one_or_none()

                if article_id is None:
                    continue

                doc.metadata["article_id"] = str(article_id)
                new_documents.append(doc)
                count_saved += 1

            except Exception:
                count_unsaved += 1
                logger.exception("Article save error")

        if new_documents:
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=500,
                chunk_overlap=50,
                separators=["\n\n", "\n", ". ", " "],
            )
            chunks = splitter.split_documents(new_documents)
            
            for chunk in chunks:
                chunk.page_content = (chunk.page_content + "\nPublished at: " + str(chunk.metadata["published_at"]))
            vector_store().add_documents(chunks)

            metrics_collector.record_article_saved(count_saved)

        logger.info("Article save completed", extra={"extra_data": {
            "saved": count_saved,
            "skipped_or_failed": count_unsaved,
            "chunks_indexed": len(chunks) if new_documents else 0,
        }})

        return count_saved, count_unsaved

    finally:
        engine.dispose()

def delete_article(delete_hour: int | None = None) -> int | None:
    """Delete expired articles and their associated embeddings."""

    if delete_hour is None:
        delete_hour = settings.delete_hour

    if delete_hour <= 0:
        raise ValueError("delete_hour must be greater than 0")

    deleted_count = 0
    failed_count = 0
    engine = get_engine()

    try:
        with engine.connect() as connection:
            result = connection.execute(
                text("""
                    SELECT id
                    FROM articles
                    WHERE published_at <
                        NOW() - (:delete_hour * INTERVAL '1 hour')
                    ORDER BY published_at ASC
                """),
                {"delete_hour": delete_hour},
            )
            expired_ids = [str(row[0]) for row in result.fetchall()]

        for article_id in expired_ids:
            try:
                with engine.begin() as connection:
                    # Delete embeddings belonging to this article
                    connection.execute(
                        text("""
                            DELETE FROM langchain_pg_embedding
                            WHERE collection_id = (
                                SELECT uuid
                                FROM langchain_pg_collection
                                WHERE name = :collection_name
                            )
                            AND cmetadata ->> 'article_id' = :article_id
                        """),
                        {
                            "collection_name":
                                settings.supabase_collection_name,
                            "article_id": article_id,
                        },
                    )
                    result = connection.execute(
                        text("""
                            DELETE FROM articles
                            WHERE id = CAST(:article_id AS UUID)
                              AND published_at <
                                  NOW() - (:delete_hour * INTERVAL '1 hour')
                        """),{"article_id": article_id, "delete_hour": delete_hour,},
                    )

                    if result.rowcount != 1:
                        raise RuntimeError(
                            f"Article was not deleted: {article_id}"
                        )
                deleted_count += 1
            except Exception:
                failed_count += 1
                logger.exception("Expired article deletion error")
        logger.info("Expired article deletion completed", extra={"extra_data": {
            "delete_hour": delete_hour,
            "found": len(expired_ids),
            "deleted": deleted_count,
            "failed": failed_count,
        }})

        return deleted_count

    finally:
        engine.dispose()


def reset_storage() -> tuple[int, str]:
    """Delete all article rows and the configured PGVector collection."""
    engine = get_engine()
    try:
        with engine.begin() as connection:
            result = connection.execute(text("DELETE FROM articles"))
            deleted_articles = result.rowcount or 0
    finally:
        engine.dispose()

    store = vector_store()
    collection_name = store.collection_name
    store.delete_collection()
    return deleted_articles, collection_name

def search_articles_with_id(
    ids: set[str] | None = None,
) -> list[Document]:
    """Retrieve articles from PostgreSQL by article IDs."""
    if not ids:
        return []

    articles: list[Document] = []
    engine = get_engine()

    try:
        query = text("""
            SELECT id, url, title, source, published_at, content
            FROM articles
            WHERE id = ANY(CAST(:ids AS UUID[]))
        """)

        article_ids = [str(UUID(article_id)) for article_id in ids]

        with engine.connect() as connection:
            rows = connection.execute(
                query,
                {"ids": article_ids},
            ).mappings().all()
        for row in rows:
            published_at = (
                row["published_at"].isoformat()
                if row["published_at"] is not None
                else None
            )
            page_content = (
                f"Title: {row['title']}\n"
                f"Source: {row['source']}\n"
                f"Published at: {published_at}\n"
                f"URL: {row['url']}\n\n"
                f"Content:\n{row['content']}"
            )
            articles.append(Document(page_content=page_content, metadata={
                        "article_id": str(row["id"]),
                        "url": row["url"],
                        "title": row["title"],
                        "source": row["source"],
                        "published_at": published_at,
                    }))
   
        return articles
    finally:
        engine.dispose()
def _parse_date(value: str) -> datetime:
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return datetime.now()

def vector_store() -> PGVector:
    embeddings = HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    return PGVector(embeddings=embeddings, collection_name=settings.supabase_collection_name,
                    connection=settings.supabase_database_url, use_jsonb=True)
