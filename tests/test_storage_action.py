
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document

from news_ai_agent import storage


ARTICLE_ID = "12345678-1234-1234-1234-123456789abc"
ARTICLE_ID_2 = "22345678-1234-1234-1234-123456789abc"


@pytest.fixture
def valid_doc():
    return Document(
        page_content="Artificial intelligence is changing technology. " * 100,
        metadata={
            "url": "https://example.com/news/1",
            "title": "AI News",
            "source": "Example",
            "published_at": "2026-10-12T10:00:00+00:00",
        },
    )


@pytest.fixture
def mock_engine():
    engine = MagicMock()
    connection = engine.begin.return_value.__enter__.return_value

    connection.execute.return_value.scalar_one_or_none.return_value = ARTICLE_ID

    return engine


def make_document(url: str) -> Document:
    return Document(
        page_content="Artificial intelligence is changing technology. " * 100,
        metadata={
            "url": url,
            "title": "AI News",
            "source": "Example",
            "published_at": "2026-10-12T10:00:00+00:00",
        },
    )


# ==================================================
# save_articles
# ==================================================

def test_save_articles_success(valid_doc, mock_engine):
    vector_store_mock = MagicMock()

    with (
        patch.object(storage, "get_engine", return_value=mock_engine),
        patch.object(storage, "_parse_date", return_value="2026-10-12T10:00:00"),
        patch.object(storage, "vector_store", return_value=vector_store_mock),
        patch.object(storage.metrics_collector, "record_article_saved") as mock_metrics,
    ):
        saved, unsaved = storage.save_articles([valid_doc])

    assert (saved, unsaved) == (1, 0)
    assert valid_doc.metadata["article_id"] == ARTICLE_ID

    connection = mock_engine.begin.return_value.__enter__.return_value
    connection.execute.assert_called_once()

    vector_store_mock.add_documents.assert_called_once()
    chunks = vector_store_mock.add_documents.call_args.args[0]

    assert len(chunks) >= 1
    assert all(chunk.metadata["article_id"] == ARTICLE_ID for chunk in chunks)

    mock_metrics.assert_called_once_with(1)
    mock_engine.dispose.assert_called_once()


def test_save_articles_duplicate_url(valid_doc, mock_engine):
    connection = mock_engine.begin.return_value.__enter__.return_value
    connection.execute.return_value.scalar_one_or_none.return_value = None

    with (
        patch.object(storage, "get_engine", return_value=mock_engine),
        patch.object(storage, "_parse_date", return_value=None),
        patch.object(storage, "vector_store") as mock_vector_store,
        patch.object(storage.metrics_collector, "record_article_saved") as mock_metrics,
    ):
        saved, unsaved = storage.save_articles([valid_doc])

    # Duplicate URLs are skipped, not counted as failed inserts.
    assert (saved, unsaved) == (0, 0)

    mock_vector_store.assert_not_called()
    mock_metrics.assert_not_called()
    mock_engine.dispose.assert_called_once()


@pytest.mark.parametrize(
    "missing_field",
    ["url", "title", "source", "published_at"],
)
def test_save_articles_missing_required_metadata(
    valid_doc,
    mock_engine,
    missing_field,
):
    valid_doc.metadata.pop(missing_field)

    with (
        patch.object(storage, "get_engine", return_value=mock_engine),
        patch.object(storage.logger, "exception") as mock_log,
        patch.object(storage, "vector_store") as mock_vector_store,
    ):
        saved, unsaved = storage.save_articles([valid_doc])

    assert (saved, unsaved) == (0, 1)

    connection = mock_engine.begin.return_value.__enter__.return_value
    connection.execute.assert_not_called()

    mock_log.assert_called_once()
    mock_vector_store.assert_not_called()
    mock_engine.dispose.assert_called_once()


def test_save_articles_database_error_is_counted_as_unsaved(
    valid_doc,
    mock_engine,
):
    connection = mock_engine.begin.return_value.__enter__.return_value
    connection.execute.side_effect = RuntimeError("Database error")

    with (
        patch.object(storage, "get_engine", return_value=mock_engine),
        patch.object(storage, "_parse_date", return_value=None),
        patch.object(storage.logger, "exception") as mock_log,
        patch.object(storage, "vector_store") as mock_vector_store,
    ):
        saved, unsaved = storage.save_articles([valid_doc])

    # save_articles catches per-article exceptions instead of re-raising.
    assert (saved, unsaved) == (0, 1)

    mock_log.assert_called_once()
    mock_vector_store.assert_not_called()
    mock_engine.dispose.assert_called_once()


def test_save_articles_continues_after_one_article_fails(
    mock_engine,
):
    doc1 = make_document("https://example.com/news/1")
    doc2 = make_document("https://example.com/news/2")

    connection = mock_engine.begin.return_value.__enter__.return_value

    first_result = MagicMock()
    first_result.scalar_one_or_none.return_value = ARTICLE_ID

    second_result = MagicMock()
    second_result.scalar_one_or_none.return_value = ARTICLE_ID_2

    connection.execute.side_effect = [
        RuntimeError("Database error"),
        second_result,
    ]

    vector_store_mock = MagicMock()

    with (
        patch.object(storage, "get_engine", return_value=mock_engine),
        patch.object(storage, "_parse_date", return_value=None),
        patch.object(storage, "vector_store", return_value=vector_store_mock),
        patch.object(storage.logger, "exception") as mock_log,
        patch.object(storage.metrics_collector, "record_article_saved") as mock_metrics,
    ):
        saved, unsaved = storage.save_articles([doc1, doc2])

    assert (saved, unsaved) == (1, 1)
    assert doc2.metadata["article_id"] == ARTICLE_ID_2

    mock_log.assert_called_once()
    vector_store_mock.add_documents.assert_called_once()
    mock_metrics.assert_called_once_with(1)
    mock_engine.dispose.assert_called_once()


def test_save_articles_empty_list(mock_engine):
    with (
        patch.object(storage, "get_engine", return_value=mock_engine),
        patch.object(storage, "vector_store") as mock_vector_store,
        patch.object(storage.metrics_collector, "record_article_saved") as mock_metrics,
    ):
        saved, unsaved = storage.save_articles([])

    assert (saved, unsaved) == (0, 0)

    mock_vector_store.assert_not_called()
    mock_metrics.assert_not_called()
    mock_engine.dispose.assert_called_once()


def test_save_articles_vector_store_error_propagates(
    valid_doc,
    mock_engine,
):
    vector_store_mock = MagicMock()
    vector_store_mock.add_documents.side_effect = RuntimeError(
        "Vector store error"
    )

    with (
        patch.object(storage, "get_engine", return_value=mock_engine),
        patch.object(storage, "_parse_date", return_value=None),
        patch.object(storage, "vector_store", return_value=vector_store_mock),
        pytest.raises(RuntimeError, match="Vector store error"),
    ):
        storage.save_articles([valid_doc])

    # The engine is disposed even when vector indexing fails.
    mock_engine.dispose.assert_called_once()


# ==================================================
# delete_article
# ==================================================

def setup_delete_engine(expired_ids):
    """Create a mocked engine for delete_article tests."""
    engine = MagicMock()

    select_connection = (
        engine.connect.return_value.__enter__.return_value
    )
    select_connection.execute.return_value.fetchall.return_value = [
        (article_id,) for article_id in expired_ids
    ]

    transaction_connection = (
        engine.begin.return_value.__enter__.return_value
    )

    embedding_result = MagicMock()
    article_result = MagicMock()
    article_result.rowcount = 1

    transaction_connection.execute.side_effect = [
        result
        for _ in expired_ids
        for result in (embedding_result, article_result)
    ]

    return engine


def test_delete_article_no_expired_articles():
    engine = setup_delete_engine([])

    with patch.object(storage, "get_engine", return_value=engine):
        deleted_count = storage.delete_article(delete_hour=24)

    assert deleted_count == 0
    engine.begin.assert_not_called()
    engine.dispose.assert_called_once()


def test_delete_article_success():
    engine = setup_delete_engine([ARTICLE_ID])

    with patch.object(storage, "get_engine", return_value=engine):
        deleted_count = storage.delete_article(delete_hour=24)

    assert deleted_count == 1
    engine.begin.assert_called_once()

    transaction_connection = (
        engine.begin.return_value.__enter__.return_value
    )
    assert transaction_connection.execute.call_count == 2

    engine.dispose.assert_called_once()


def test_delete_article_multiple_articles():
    engine = setup_delete_engine([ARTICLE_ID, ARTICLE_ID_2])

    with patch.object(storage, "get_engine", return_value=engine):
        deleted_count = storage.delete_article(delete_hour=24)

    assert deleted_count == 2
    assert engine.begin.call_count == 2
    engine.dispose.assert_called_once()


@pytest.mark.parametrize("delete_hour", [0, -1])
def test_delete_article_invalid_hour(delete_hour):
    with patch.object(storage, "get_engine") as mock_get_engine:
        with pytest.raises(ValueError, match="greater than 0"):
            storage.delete_article(delete_hour=delete_hour)

    mock_get_engine.assert_not_called()


def test_delete_article_failure_continues_to_next_article():
    engine = setup_delete_engine([ARTICLE_ID, ARTICLE_ID_2])

    connection = engine.begin.return_value.__enter__.return_value

    embedding_result = MagicMock()
    article_result = MagicMock()
    article_result.rowcount = 1

    connection.execute.side_effect = [
        RuntimeError("Database error"),
        embedding_result,
        article_result,
    ]

    with (
        patch.object(storage, "get_engine", return_value=engine),
        patch.object(storage.logger, "exception") as mock_log,
    ):
        deleted_count = storage.delete_article(delete_hour=24)

    assert deleted_count == 1
    assert engine.begin.call_count == 2
    mock_log.assert_called_once()
    engine.dispose.assert_called_once()


def test_delete_article_database_select_error():
    engine = setup_delete_engine([])
    select_connection = (
        engine.connect.return_value.__enter__.return_value
    )
    select_connection.execute.side_effect = RuntimeError("Database error")

    with (
        patch.object(storage, "get_engine", return_value=engine),
        pytest.raises(RuntimeError, match="Database error"),
    ):
        storage.delete_article(delete_hour=24)

    engine.dispose.assert_called_once()
    engine.begin.assert_not_called()
