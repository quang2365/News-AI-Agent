"""Ingestion path: collect, deduplicate, chunk, embed, and persist."""
from news_ai_agent.sources import collect_news
from news_ai_agent.storage import  vector_store
from news_ai_agent.news_filter import filter_documents
from news_ai_agent.storage import save_articles
from news_ai_agent.monitoring import get_logger
from news_ai_agent.config import get_settings

settings = get_settings()
logger = get_logger()
def ingest(limit: int) -> tuple[int, int, int]:
    """Filter and persist accepted news articles."""
    documents = collect_news(limit)
    result = filter_documents(documents)
    saved, skipped = save_articles(result.accepted)
    return len(documents), saved, skipped
