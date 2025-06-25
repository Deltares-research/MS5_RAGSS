from functools import singledispatch

from langchain.text_splitter import RecursiveCharacterTextSplitter


@singledispatch
def chunk_text(
    text: dict | list | str, chunk_size: int = 500, chunk_overlap: int = 200
):
    """
    Splits the input text into chunks of specified size with a specified overlap.

    Parameters
    ----------
    text : dict | str
        The text to be split into chunks.
    chunk_size : int, optional
        The size of each chunk. Default is 500.
    chunk_overlap : int, optional
        The number of overlapping characters between consecutive chunks. Default is 200.

    Returns
    -------
    list of str
        A list of text chunks.
    """
    raise NotImplementedError(
        f"chunk_text is not implemented for type {type(text)}. Please provide a dict or str and check your input."
    )


@chunk_text.register
def _(text: str, chunk_size: int = 500, chunk_overlap: int = 200):
    """
    Implementation of chunk_text for string input.
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return text_splitter.split_text(text)


@chunk_text.register
def _(text: list, chunk_size: int = 500, chunk_overlap: int = 200):
    """
    Implementation of chunk_text for list (of strings) input.
    """
    return [
        chunk_text(t, chunk_size=chunk_size, chunk_overlap=chunk_overlap) for t in text
    ]


@chunk_text.register
def _(text: dict, chunk_size: int = 500, chunk_overlap: int = 200):
    """
    Implementation of chunk_text for dictionary (of strings) input.
    """
    list_representation = [k + ": " + v for k, v in text.items()]
    return chunk_text(
        list_representation, chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
