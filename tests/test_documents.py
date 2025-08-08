from unittest.mock import MagicMock, patch

import pytest

from ms5_ragss.data_processing.documents import (
    async_load_and_split_pdfs,
    load_and_split_pdfs,
)


@pytest.fixture
def mock_loader():
    with patch("ms5_ragss.data_processing.documents.PyMuPDFLoader") as mock_loader_cls:
        mock_loader_instance = MagicMock()
        mock_loader_cls.return_value = mock_loader_instance
        yield mock_loader_instance


@pytest.fixture
def mock_chunk_text():
    with patch("ms5_ragss.data_processing.documents.chunk_text") as mock_chunk:
        yield mock_chunk


def test_load_and_split_pdfs_single_file(mock_loader, mock_chunk_text):
    mock_loader.load.return_value = ["doc1"]
    mock_chunk_text.return_value = [["chunk1", "chunk2"]]
    pdf_files = ["file1.pdf"]

    result = load_and_split_pdfs(pdf_files, chunk_size=100, chunk_overlap=10)

    mock_loader.load.assert_called_once()
    mock_chunk_text.assert_called_once_with(["doc1"], 100, 10)
    assert result == [["chunk1", "chunk2"]]


def test_load_and_split_pdfs_multiple_files(mock_loader, mock_chunk_text):
    # Simulate two files, each returning different chunks
    def chunk_side_effect(documents, chunk_size, chunk_overlap):
        if documents == ["doc1"]:
            return [["a1", "a2"]]
        elif documents == ["doc2"]:
            return [["b1"]]

    mock_loader.load.side_effect = [["doc1"], ["doc2"]]
    mock_chunk_text.side_effect = chunk_side_effect
    pdf_files = ["file1.pdf", "file2.pdf"]

    result = load_and_split_pdfs(pdf_files, chunk_size=50, chunk_overlap=5)

    assert result == [["a1", "a2"], ["b1"]]
    assert mock_loader.load.call_count == 2
    assert mock_chunk_text.call_count == 2


def test_load_and_split_pdfs_empty_list(mock_loader, mock_chunk_text):
    pdf_files = []
    result = load_and_split_pdfs(pdf_files)
    assert result == []
    mock_loader.load.assert_not_called()
    mock_chunk_text.assert_not_called()


@pytest.mark.asyncio
@patch("ms5_ragss.data_processing.documents.PyMuPDFLoader")
@patch("ms5_ragss.data_processing.documents.chunk_text")
def test_async_load_and_split_pdfs_returns_chunks(mock_chunk_text, mock_loader_cls):
    # Setup mocks
    mock_loader_instance1 = MagicMock()
    mock_loader_instance2 = MagicMock()
    mock_loader_cls.side_effect = [mock_loader_instance1, mock_loader_instance2]
    mock_loader_instance1.load.return_value = ["doc1"]
    mock_loader_instance2.load.return_value = ["doc2"]
    mock_chunk_text.side_effect = [[["chunk1a", "chunk1b"]], [["chunk2a"]]]

    pdf_files = ["file1.pdf", "file2.pdf"]
    result = async_load_and_split_pdfs(pdf_files, chunk_size=100, chunk_overlap=10)

    assert result == [["chunk1a", "chunk1b"], ["chunk2a"]]
    assert mock_loader_cls.call_count == 2
    assert mock_chunk_text.call_count == 2
    mock_loader_instance1.load.assert_called_once()
    mock_loader_instance2.load.assert_called_once()


@pytest.mark.asyncio
@patch("ms5_ragss.data_processing.documents.PyMuPDFLoader")
@patch("ms5_ragss.data_processing.documents.chunk_text")
def test_async_load_and_split_pdfs_empty_list(mock_chunk_text, mock_loader_cls):
    pdf_files = []
    result = async_load_and_split_pdfs(pdf_files)
    assert result == []
    mock_loader_cls.assert_not_called()
    mock_chunk_text.assert_not_called()
