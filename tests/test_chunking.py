from unittest.mock import MagicMock, patch

import pytest
from langchain.text_splitter import RecursiveCharacterTextSplitter

from ms5_ragss.data_processing.chunk import chunk_text


@pytest.fixture
def mock_splitter():
    with patch(
        "ms5_ragss.data_processing.chunk.RecursiveCharacterTextSplitter"
    ) as mock_cls:
        instance = MagicMock()
        instance.split_text.side_effect = lambda text: [f"chunked:{text}"]
        mock_cls.return_value = instance
        yield mock_cls


def test_chunk_mock_text_str(mock_splitter):
    text = "Hello world"
    result = chunk_text(text, chunk_size=10, chunk_overlap=2)
    assert result == ["chunked:Hello world"]
    mock_splitter.assert_called_once_with(chunk_size=10, chunk_overlap=2)
    mock_splitter.return_value.split_text.assert_called_once_with(text)


def test_chunk_mock_text_list(mock_splitter):
    texts = ["foo", "bar"]
    result = chunk_text(texts, chunk_size=5, chunk_overlap=1)
    assert result == [["chunked:foo"], ["chunked:bar"]]
    assert mock_splitter.return_value.split_text.call_count == 2


def test_chunk_mock_text_dict(mock_splitter):
    d = {"a": "apple", "b": "banana"}
    result = chunk_text(d, chunk_size=8, chunk_overlap=3)
    # The dict is converted to ["a: apple", "b: banana"]
    assert result == [["chunked:a: apple"], ["chunked:b: banana"]]
    calls = [((f"{k}: {v}",),) for k, v in d.items()]
    # There should be two calls to split_text
    assert mock_splitter.return_value.split_text.call_count == 2


def test_chunk_text_not_implemented():
    class Dummy:
        pass

    with pytest.raises(NotImplementedError):
        chunk_text(Dummy())
