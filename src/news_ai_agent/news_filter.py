
"""Filter AI-related news before persisting articles."""

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
import logging
import re
from collections import Counter

from langchain_core.documents import Document

from news_ai_agent.monitoring import get_logger
from news_ai_agent.utils import get_engine
from news_ai_agent.config import get_settings

from sqlalchemy import text

logger = get_logger()
settings = get_settings()
MAX_ARTICLE_AGE = timedelta(hours=settings.delete_hour)
MIN_CONTENT_WORDS = settings.min_words_per_articles

# Các từ khóa thể hiện chủ đề AI khá rõ.
STRONG_KEYWORDS = (
    "artificial intelligence",
    "trí tuệ nhân tạo",
    "machine learning",
    "học máy",
    "deep learning",
    "mô hình ngôn ngữ lớn",
    "large language model",
    "llm",
    "generative ai",
    "generative artificial intelligence",
    "generative model",
    "mô hình tạo sinh",
    "ai tạo sinh",
    "chatgpt",
    "openai",
    "anthropic",
    "neural network",
    "mạng nơ-ron",
    "foundation model",
    "mô hình nền tảng",
    "multimodal model",
    "mô hình đa phương thức",
    "large multimodal model",
    "transformer model",
    "reinforcement learning",
    "học tăng cường",
    "retrieval augmented generation",
    "retrieval-augmented generation",
    "rag",
    "fine-tuning",
    "fine tuning",
    "instruction tuning",
    "lora",
    "qlora",
    "embedding model",
    "vector database",
    "ai agent",
    "ai agents",
    "tác tử ai",
    "autonomous agent",
    "diffusion model",
    "mô hình khuếch tán",
    "generative adversarial network",
    "gan model",
    "speech recognition",
    "text to speech",
    "speech to text",
    "optical character recognition",
    "ocr model",
    "ai safety",
    "ai alignment",
    "responsible ai",
    "ai regulation",
    "ai governance",
    "prompt engineering",
    "machine reasoning",
    "model inference",
)

# Các từ khóa có thể liên quan AI nhưng cũng xuất hiện
# trong tin công nghệ thông thường.
AMBIGUOUS_KEYWORDS = (
    "chatbot",
    "robot",
    "gpu",
    "chip ai",
    "bán dẫn",
    "semiconductor",
    "computer vision",
    "thị giác máy tính",
    "natural language processing",
    "xử lý ngôn ngữ tự nhiên",
    "automation",
    "tự động hóa",
    "robotics",
    "robotics ai",
    "autonomous vehicle",
    "xe tự hành",
    "edge ai",
    "edge computing",
    "ai chip",
    "tpu",
    "npu",
    "data center",
    "hạ tầng ai",
    "ai infrastructure",
    "synthetic data",
    "dữ liệu tổng hợp",
)

ALL_KEYWORDS = STRONG_KEYWORDS + AMBIGUOUS_KEYWORDS




@dataclass
class FilterResult:
    accepted: list[Document]
    rejected: list[tuple[Document, str]]


def _normalize(value: str) -> str:
    """Normalize text for simple case-insensitive keyword matching."""
    return re.sub(r"\s+", " ", value.casefold()).strip()

def _parse_published_at(value: object) -> datetime | None:
    """Parse common RSS dates and ISO-8601 timestamps into UTC."""
    if not isinstance(value, str) or not value.strip():
        return None

    value = value.strip()
    parsed: datetime | None = None

    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        try:
            parsed = parsedate_to_datetime(value)
        except (TypeError, ValueError, OverflowError):
            return None

    if parsed is None:
        return None
    
    if parsed.tzinfo is None:
        return None

    return parsed.astimezone(timezone.utc)

def _get_all_url() -> set[str]:
    engine = get_engine()
    try:
        with engine.connect() as connection:
            result = connection.execute(
                text("""
                    SELECT url
                    FROM articles
                    WHERE url IS NOT NULL
                """)
            )
            return set(result.scalars().all())
    finally:
        engine.dispose()


def _word_count(content: str) -> int:
    """Count whitespace-separated words in article content."""
    return len(content.split())


def _find_keywords(content: str) -> tuple[list[str], list[str]]:
    normalized = _normalize(content)

    strong = [
        keyword
        for keyword in STRONG_KEYWORDS
        if _normalize(keyword) in normalized
    ]
    ambiguous = [
        keyword
        for keyword in AMBIGUOUS_KEYWORDS
        if _normalize(keyword) in normalized
    ]
    return strong, ambiguous

def filter_document(
    document: Document,
    *,
    now: datetime | None = None,
    existing_urls: set[str] | None = None,
) -> tuple[bool, str]:
    """Return (accepted, reason) for a single article."""
    metadata = document.metadata
    for field in ("url", "title", "source", "published_at"):
        value = metadata.get(field)
        if not isinstance(value, str) or not value.strip():
            return False, f"missing_or_invalid_{field}"
        
    url = metadata["url"]
    if existing_urls is not None and url in existing_urls:
        return False, "duplicated_url"
        
        
    published_at = _parse_published_at(metadata["published_at"])
    if published_at is None:
        return False, "invalid_published_at"


    current_time = now or datetime.now(timezone.utc)
    if current_time.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    
    
    current_time = current_time.astimezone(timezone.utc)
    if published_at > current_time:
        return False, "published_in_future"


    if current_time - published_at > MAX_ARTICLE_AGE:
        return False, "article_expired"


    content = document.page_content.strip()
    if _word_count(content) < MIN_CONTENT_WORDS:
        return False, "content_under_300_words"


    title = metadata["title"]
    searchable_text = f"{title}\n{content}"
    strong, ambiguous = _find_keywords(searchable_text)


    if not strong and not ambiguous:
        return False, "no_ai_relevance_signals"

    if strong:
        return True, f"strong_keyword_match:{', '.join(strong)}"


def filter_documents(
    documents: list[Document],
    *,
    now: datetime | None = None,
) -> FilterResult:
    """Filter a batch and retain reasons for all rejected articles."""
    accepted: list[Document] = []
    rejected: list[tuple[Document, str]] = []
    rejection_counts: Counter[str] = Counter()

    existing_urls = set(_get_all_url())
    seen_urls = set(existing_urls)

    for document in documents:
        url = document.metadata.get("url")

        if not isinstance(url, str) or not url.strip():
            rejected.append((document, "missing_or_invalid_url"))
            rejection_counts["missing_or_invalid_url"] += 1
            continue
        if url in seen_urls:
            rejected.append((document, "duplicated_url"))
            rejection_counts["duplicated_url"] += 1
            continue
        seen_urls.add(url)
        try:
            is_accepted, reason = filter_document(
                document,
                now=now,
                existing_urls=existing_urls,
            )
        except Exception:
            logger.exception("Unexpected filtering error")
            is_accepted, reason = False, "unexpected_filter_error"
        if is_accepted:
            accepted.append(document)
        else:
            rejected.append((document, reason))
            rejection_counts[reason] += 1

    logger.info("News filtering finished", extra={"extra_data": {
        "total": len(documents),
        "accepted": len(accepted),
        "rejected": len(rejected),
        "rejection_counts": dict(rejection_counts),
    }})

    return FilterResult(accepted=accepted, rejected=rejected)
