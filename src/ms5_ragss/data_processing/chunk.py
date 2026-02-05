from functools import singledispatch

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


@singledispatch
def chunk_text(
    text: dict | list | str | Document,
    chunk_size: int = 500,
    chunk_overlap: int = 200,
    metadata: dict = None,
):
    """
    Splits the input text into chunks of specified size with a specified overlap.

    Parameters
    ----------
    text : dict | str | list | Document
        The input text to be split. Can be a string, a list of strings or langchain Document objects, or a dictionary (which will be converted to a list of "key: value" strings).
        The text to be split into chunks.
    chunk_size : int, optional
        The size of each chunk. Default is 500.
    chunk_overlap : int, optional
        The number of overlapping characters between consecutive chunks. Default is 200.
    metadata : dict, optional
        Metadata to be associated with the langchain Document objects. Default is None.

    Returns
    -------
    list of str
        A list of text chunks.
    """
    raise NotImplementedError(
        f"chunk_text is not implemented for type {type(text)}. "
        "Please provide a dict, list, str or Document and check your input."
    )


@chunk_text.register
def _(
    text: str,
    chunk_size: int = 500,
    chunk_overlap: int = 200,
    source: str = "unknown_source",
):
    """
    Implementation of chunk_text for string input.
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    splitted_texts = text_splitter.split_text(text)
    documents = [
        Document(page_content=chunk, metadata={"source": source})
        for chunk in splitted_texts
    ]
    return documents


@chunk_text.register
def _(
    text: list,
    chunk_size: int = 500,
    chunk_overlap: int = 200,
    source: str = "unknown_source",
):
    """
    Implementation of chunk_text for list (of strings or Documents) input.
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    if all([isinstance(t, str) for t in text]):
        metadatas = [{"source": source} for _ in text]
        documents = text_splitter.create_documents(text, metadatas=metadatas)
    elif all([isinstance(t, Document) for t in text]):
        documents = text_splitter.split_documents(text)
    else:
        raise ValueError(
            "When trying to generate documents from a list, 'text' should be a "
            "list of strings or langchain Document objects."
        )
    return documents


@chunk_text.register
def _(
    text: dict,
    chunk_size: int = 500,
    chunk_overlap: int = 200,
    source: str = "unknown_source",
):
    """
    Implementation of chunk_text for dictionary (of strings) input.
    """
    list_representation = [k + ": " + v for k, v in text.items()]

    return chunk_text(
        list_representation,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        source=source,
    )


@chunk_text.register
def _(text: Document, chunk_size: int = 500, chunk_overlap: int = 200):
    """
    Implementation of chunk_text of a single langchain Document object.
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return text_splitter.split_documents([text])
