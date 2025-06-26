from uuid import uuid4

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_core.documents import Document

from ms5_ragss.data_processing.chunk import chunk_text


def load_and_split_pdfs(
    pdf_files: list[str],
    chunk_size: int = 500,
    chunk_overlap: int = 200,
) -> list[list[str]]:
    """
    Load and split PDF files into chunks.

    Parameters
    ----------
    pdf_files : list of str
        List of paths to PDF files.
    chunk_size : int, optional
        Size of each chunk. Default is 500.
    chunk_overlap : int, optional
        Number of overlapping characters between chunks. Default is 200.

    Returns
    -------
    list of list of str
        A list containing lists of text chunks for each PDF file.
    """
    all_chunks = []

    for pdf_file in pdf_files:
        loader = PyMuPDFLoader(pdf_file)
        documents = loader.load()
        chunks = chunk_text(documents, chunk_size, chunk_overlap)
        all_chunks += chunks

    return all_chunks


def index_documents(documents: list[Document]) -> list[Document]:
    """
    Generate unique UUIDs for each document in the list.
    """
    uuids = [str(uuid4()) for _ in range(len(documents))]
    return uuids
