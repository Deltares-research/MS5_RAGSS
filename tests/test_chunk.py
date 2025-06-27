import pytest
from langchain_core.documents import Document

from ms5_ragss.data_processing.chunk import chunk_text


@pytest.fixture
def sample_text():
    return "This is a sample text. " * 50  # long enough for chunking


@pytest.fixture
def sample_list_of_strings():
    return ["First document text.", "Second document text."]


@pytest.fixture
def sample_dict():
    return {"title": "Sample Title", "body": "Sample Body"}


@pytest.fixture
def sample_document():
    return Document(
        page_content="Document content.", metadata={"source": "test_source"}
    )


def test_chunk_text_str(sample_text):
    docs = chunk_text(
        sample_text, chunk_size=50, chunk_overlap=10, source="test_source"
    )
    assert isinstance(docs, list)
    assert all(isinstance(doc, Document) for doc in docs)
    assert all(doc.metadata["source"] == "test_source" for doc in docs)
    assert any(len(doc.page_content) <= 50 for doc in docs)


def test_chunk_text_list_of_strings(sample_list_of_strings):
    docs = chunk_text(
        sample_list_of_strings, chunk_size=20, chunk_overlap=5, source="list_source"
    )
    assert isinstance(docs, list)
    assert all(isinstance(doc, Document) for doc in docs)
    assert all(doc.metadata["source"] == "list_source" for doc in docs)


def test_chunk_text_list_of_documents(sample_list_of_strings):
    docs_input = [
        Document(page_content=t, metadata={"source": "orig"})
        for t in sample_list_of_strings
    ]
    docs = chunk_text(docs_input, chunk_size=10, chunk_overlap=2)
    assert isinstance(docs, list)
    assert all(isinstance(doc, Document) for doc in docs)


def test_chunk_text_dict(sample_dict):
    docs = chunk_text(sample_dict, chunk_size=20, chunk_overlap=5, source="dict_source")
    assert isinstance(docs, list)
    assert all(isinstance(doc, Document) for doc in docs)
    assert all(doc.metadata["source"] == "dict_source" for doc in docs)


def test_chunk_text_document(sample_document):
    docs = chunk_text(sample_document, chunk_size=10, chunk_overlap=2)
    assert isinstance(docs, list)
    assert all(isinstance(doc, Document) for doc in docs)


def test_chunk_text_invalid_type():
    with pytest.raises(NotImplementedError):
        chunk_text(12345)
