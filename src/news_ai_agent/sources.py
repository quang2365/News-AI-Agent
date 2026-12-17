"""News source collection."""

import feedparser
from langchain_core.documents import Document
from sqlalchemy import text
import trafilatura

from news_ai_agent.utils import get_engine
from news_ai_agent.monitoring import get_logger 


RSS_URLS = {
    # Vietnamese technology news
    "vnexpress_sohoa": "https://vnexpress.net/rss/so-hoa.rss",
    "genk_ai": "https://genk.vn/rss/ai.rss",
    "genk_ict": "https://genk.vn/rss/tin-ict.rss",
    "tuoitre_congnghe": "https://tuoitre.vn/rss/cong-nghe.rss",

    # International AI news
    "techcrunch_ai": (
        "https://techcrunch.com/category/artificial-intelligence/feed/"
    ),
    "theverge_ai": (
        "https://www.theverge.com/rss/ai-artificial-intelligence/index.xml"
    ),
    "mit_technology_review_ai": (
        "https://www.technologyreview.com/topic/artificial-intelligence/feed"
    ),
    "venturebeat_ai": "https://venturebeat.com/category/ai/feed/",
    "wired_ai": "https://www.wired.com/feed/tag/ai/latest/rss",
    "ars_technica": "https://feeds.arstechnica.com/arstechnica/index",
    "ieee_spectrum_ai": (
        "https://spectrum.ieee.org/feeds/topic/artificial-intelligence.rss"
    ),
    "guardian_ai": (
        "https://www.theguardian.com/technology/artificialintelligenceai/rss"
    ),
    "marktechpost": "https://www.marktechpost.com/feed/",
    "the_decoder": "https://the-decoder.com/feed/",
    "ai_news": "https://www.artificialintelligence-news.com/feed/",

    # General technology and developer news
    "hacker_news": "https://news.ycombinator.com/rss",
    "infoq_ai_ml": "https://feed.infoq.com/ai-ml-data-eng/",

    # Research and official engineering blogs
    "arxiv_ai": "https://rss.arxiv.org/rss/cs.AI",
    "huggingface_blog": "https://huggingface.co/blog/feed.xml",
    "google_research": "https://research.google/blog/rss/",
    "deeplearning_ai_batch": "https://www.deeplearning.ai/the-batch/feed/",
    "import_ai": "https://importai.substack.com/feed",
}


logger = get_logger()
def collect_news(limit: int = 100) -> list[Document]:
    """Collect up to ``limit`` articles from each RSS source.

    The limit is applied independently per source, so the maximum batch size
    is ``limit * len(RSS_URLS)`` before filtering.
    """
    if limit <= 0:
        return []

    documents = []

    for source, rss_url in RSS_URLS.items():
        feed = feedparser.parse(rss_url)
        source_count = 0

        for entry in feed.entries:
            if source_count >= limit:
                break

            url = entry.get("link", "").strip()
            if not url:
                continue

            downloaded = trafilatura.fetch_url(url)
            content = trafilatura.extract(downloaded) if downloaded else None
            content = content or entry.get("summary", "")

            if not content:
                continue

            documents.append(
                Document(
                    page_content=(
                        f"Title: {entry.get('title', '')}\n\n{content}"
                    ),
                    metadata={
                        "source": source,
                        "url": url,
                        "title": entry.get("title", ""),
                        "published_at": entry.get("published", ""),
                    },
                )
            )
            source_count += 1

    return documents
