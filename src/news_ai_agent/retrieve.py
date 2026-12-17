"""Retrieval path: vector search followed by grounded LLM generation."""
from langchain_core.output_parsers import StrOutputParser

from langchain_core.documents import Document
from langchain_openai import ChatOpenAI
from news_ai_agent.config import get_settings
from news_ai_agent.monitoring import get_metrics_collector, RequestTimer
from news_ai_agent.prompts import ANSWER_PROMPT, QUERY_EXPANSION_PROMPT
from news_ai_agent.model import QueryVariants
from news_ai_agent.storage import search_articles_with_id, vector_store
from datetime import datetime
from zoneinfo import ZoneInfo
import json
import re
settings = get_settings()
metric_collector = get_metrics_collector()
vector_store = vector_store()

def llm():
    return ChatOpenAI(base_url=settings.base_url,
                     api_key=settings.open_api_key,
                     model=settings.model_name)
    
    
def get_current_date_info() -> dict[str, str]:
    now = datetime.now(ZoneInfo("Asia/Ho_Chi_Minh"))

    return {
        "current_date": now.strftime("%Y-%m-%d"),
        "timezone": "Asia/Ho_Chi_Minh",
    }
    
    
def generate_query_variants(query: str, limit: int = 3) -> list[str]:
    settings = get_settings()
    llm = ChatOpenAI(
        base_url=settings.base_url,
        api_key=settings.open_api_key,
        model=settings.model_name,
    )
    raw_result = (QUERY_EXPANSION_PROMPT | llm).invoke(
        {"query": query, "limit": limit}
    )
    raw_text = raw_result.content if hasattr(raw_result, "content") else str(raw_result)
    try:
        result = QueryVariants.model_validate(json.loads(raw_text))
    except (json.JSONDecodeError, TypeError, ValueError):
        result = QueryVariants(queries=[])
    queries = [query]
    seen = {query.casefold()}
    for item in result.queries:
        item = item.strip()
        if item and item.casefold() not in seen:
            queries.append(item)
            seen.add(item.casefold())
    return queries[:limit + 1]


def normalize_question_date(question: str) -> str:
    """Replace relative date expressions with the current date."""
    current_date = get_current_date_info()
    date = current_date["current_date"]
    patterns = [
        r"\btoday\b",
        r"\bhôm nay\b",
        r"\bngày hôm nay\b",
    ]
    normalize_question = question
    for pattern in patterns:
        normalize_question = re.sub(
            pattern, date, normalize_question, flags=re.IGNORECASE)
    return normalize_question

def vector_search(queries: list[str]) -> list[Document]:
    seen_ids: set[str] = set()
    for query in queries:
        articles = vector_store.similarity_search(query, k=10)
        for article in articles:
            article_id = article.metadata.get("article_id")
            if article_id and article_id not in seen_ids:
                seen_ids.add(article_id)
    content = search_articles_with_id(seen_ids)
    return content

