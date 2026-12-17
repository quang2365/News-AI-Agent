"""Data refresh and storage reset operations."""

import argparse

from news_ai_agent.config import get_settings
from news_ai_agent.ingest import ingest
from news_ai_agent.monitoring import get_logger
from news_ai_agent.storage import delete_article, reset_storage

logger = get_logger()

def reset_data() -> tuple[int, str]:
    """CLI entry point for a confirmed full reset."""
    deleted, collection = reset_storage()
    logger.info(f"Deleted {deleted} articles and collection PGVector '{collection}'.",extra={"extra_data":{"deleted":f"{deleted}","collection":f"{collection}"}})
    return deleted, collection


def refresh_data() -> dict[str, int]:
    settings = get_settings()
    try:
        deleted = delete_article(settings.delete_hour)
        collected, saved, skipped = ingest(20)
        logger.info(
            "Data refresh completed",
            extra={
                "extra_data": {
                    "deleted": deleted,
                    "collected": collected,
                    "saved": saved,
                    "skipped": skipped,
                }
            },
        )
        return {
            "deleted": deleted,
            "collected": collected,
            "saved": saved,
            "skipped": skipped,
        }
    except Exception:
        logger.exception("Data refresh failed")
        raise
