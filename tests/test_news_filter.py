
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pytest
from langchain_core.documents import Document

from news_ai_agent import news_filter


NOW = datetime(2026, 10, 13, 12, 0, tzinfo=timezone.utc)


def make_document(
    content: str = "Artificial intelligence " * 350,
    *,
    url: str = "https://example.com/news/1",
    title: str = "AI News",
    source: str = "Example",
    published_at: datetime | None = None,
) -> Document:
    published_at = published_at or NOW

    return Document(
        page_content=content,
        metadata={
            "url": url,
            "title": title,
            "source": source,
            "published_at": published_at.isoformat(),
        },
    )


@pytest.fixture
def mock_existing_urls():
    with patch.object(
        news_filter,
        "_get_all_url",
        return_value=set(),
    ) as mock:
        yield mock


# -------------------------
# Tests for filter_document
# -------------------------

def test_accept_valid_ai_article():
    doc = make_document()

    accepted, reason = news_filter.filter_document(
        doc,
        now=NOW,
        existing_urls=set(),
    )

    assert accepted is True
    assert reason.startswith("strong_keyword_match:")


def test_reject_content_under_300_words(mock_existing_urls):
    doc = make_document(content="Artificial intelligence " * 100)

    accepted, reason = news_filter.filter_document(doc, now=NOW)

    assert accepted is False
    assert reason == "content_under_300_words"


def test_reject_article_older_than_48_hours(mock_existing_urls):
    doc = make_document(
        published_at=NOW - timedelta(hours=49),
    )

    accepted, reason = news_filter.filter_document(doc, now=NOW)

    assert accepted is False
    assert reason == "article_expired"


def test_accept_article_exactly_48_hours_old(mock_existing_urls):
    doc = make_document(
        published_at=NOW - timedelta(hours=48),
    )

    accepted, reason = news_filter.filter_document(doc, now=NOW)

    assert accepted is True
    assert reason.startswith("strong_keyword_match:")


def test_reject_invalid_publication_date(mock_existing_urls):
    doc = make_document()
    doc.metadata["published_at"] = "invalid-date"

    accepted, reason = news_filter.filter_document(doc, now=NOW)

    assert accepted is False
    assert reason == "invalid_published_at"


def test_reject_missing_required_metadata(mock_existing_urls):
    required_fields = ["url", "title", "source", "published_at"]

    for field in required_fields:
        doc = make_document()
        doc.metadata.pop(field)

        accepted, reason = news_filter.filter_document(doc, now=NOW)

        assert accepted is False
        assert reason == f"missing_or_invalid_{field}"


def test_reject_existing_url():
    doc = make_document()
    existing_urls = {doc.metadata["url"]}

    accepted, reason = news_filter.filter_document(
        doc,
        now=NOW,
        existing_urls=existing_urls,
    )

    assert accepted is False
    assert reason == "duplicated_url"


def test_reject_future_article(mock_existing_urls):
    doc = make_document(
        published_at=NOW + timedelta(minutes=1),
    )

    accepted, reason = news_filter.filter_document(doc, now=NOW)

    assert accepted is False
    assert reason == "published_in_future"


def test_reject_article_without_ai_keywords(mock_existing_urls):
    doc = make_document(
        content="The weather is sunny today. " * 350,
    )

    accepted, reason = news_filter.filter_document(doc, now=NOW)

    assert accepted is False
    assert reason == "no_ai_relevance_signals"


def test_reject_naive_now(mock_existing_urls):
    doc = make_document()
    naive_now = datetime(2026, 10, 13, 12, 0)

    with pytest.raises(ValueError, match="timezone-aware"):
        news_filter.filter_document(doc, now=naive_now)


# -------------------------
# Tests for filter_documents
# -------------------------

def test_filter_documents_accepts_valid_article():
    doc = make_document()

    with (
        patch.object(news_filter, "_get_all_url", return_value=set()),
        patch.object(
            news_filter,
            "filter_document",
            return_value=(True, "strong_keyword_match:artificial intelligence"),
        ) as mock_filter,
    ):
        result = news_filter.filter_documents([doc], now=NOW)

    assert result.accepted == [doc]
    assert result.rejected == []
    mock_filter.assert_called_once()


def test_filter_documents_rejects_duplicate_urls_in_batch():
    doc1 = make_document(url="https://example.com/news/1")
    doc2 = make_document(url="https://example.com/news/1")

    with (
        patch.object(news_filter, "_get_all_url", return_value=set()),
        patch.object(
            news_filter,
            "filter_document",
            return_value=(True, "strong_keyword_match:artificial intelligence"),
        ) as mock_filter,
    ):
        result = news_filter.filter_documents([doc1, doc2], now=NOW)

    assert result.accepted == [doc1]
    assert len(result.rejected) == 1
    assert result.rejected[0] == (doc2, "duplicated_url")

    # The second document is rejected before individual filtering.
    assert mock_filter.call_count == 1


def test_filter_documents_rejects_url_already_in_database():
    doc = make_document()
    url = doc.metadata["url"]

    with (
        patch.object(
            news_filter,
            "_get_all_url",
            return_value={url},
        ),
        patch.object(news_filter, "filter_document") as mock_filter,
    ):
        result = news_filter.filter_documents([doc], now=NOW)

    assert result.accepted == []
    assert result.rejected == [(doc, "duplicated_url")]
    mock_filter.assert_not_called()


def test_filter_documents_queries_existing_urls_once():
    docs = [
        make_document(url=f"https://example.com/news/{i}")
        for i in range(3)
    ]

    with (
        patch.object(news_filter, "_get_all_url", return_value=set()) as mock_urls,
        patch.object(
            news_filter,
            "filter_document",
            return_value=(True, "strong_keyword_match:artificial intelligence"),
        ),
    ):
        result = news_filter.filter_documents(docs, now=NOW)

    mock_urls.assert_called_once()
    assert len(result.accepted) == 3
    assert result.rejected == []


def test_filter_documents_records_filter_failure():
    doc = make_document()

    with (
        patch.object(news_filter, "_get_all_url", return_value=set()),
        patch.object(
            news_filter,
            "filter_document",
            side_effect=RuntimeError("Unexpected failure"),
        ),
        patch.object(news_filter.logger, "exception") as mock_log,
    ):
        result = news_filter.filter_documents([doc], now=NOW)

    assert result.accepted == []
    assert result.rejected == [(doc, "unexpected_filter_error")]
    mock_log.assert_called_once()


def test_filter_documents_handles_empty_batch():
    with patch.object(
        news_filter,
        "_get_all_url",
        return_value=set(),
    ) as mock_urls:
        result = news_filter.filter_documents([], now=NOW)

    assert result.accepted == []
    assert result.rejected == []
    mock_urls.assert_called_once()
