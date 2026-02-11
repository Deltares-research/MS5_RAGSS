import asyncio
from uuid import uuid4

import pandas as pd
from geost.base import LayeredData
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_core.documents import Document
from tqdm import tqdm

from ms5_ragss.data_processing.chunk import chunk_text
from ms5_ragss.utils import MainLithology5104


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

    for pdf_file in tqdm(pdf_files):
        loader = PyMuPDFLoader(pdf_file)
        try:
            documents = loader.load()
            chunks = chunk_text(documents, chunk_size, chunk_overlap)
            all_chunks += chunks
        except Exception as e:
            print(f"Error processing {pdf_file}: {e}")

    return all_chunks


def async_load_and_split_pdfs(
    pdf_files: list[str],
    chunk_size: int = 500,
    chunk_overlap: int = 200,
) -> list[list[str]]:
    """
    Asynchronously load and split PDF files into chunks.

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
    cr = __async_load_and_split_pdfs(pdf_files, chunk_size, chunk_overlap)
    result = asyncio.run(cr)
    return result


async def __async_load_and_split_pdfs(
    pdf_files: list[str],
    chunk_size: int = 500,
    chunk_overlap: int = 200,
) -> list[list[str]]:
    """
    Asynchronously load and split PDF files into chunks.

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
    loop = asyncio.get_running_loop()
    all_chunks = []

    async def process_pdf(pdf_file):
        loader = PyMuPDFLoader(pdf_file)
        try:
            documents = await loop.run_in_executor(None, loader.load)
            chunks = chunk_text(documents, chunk_size, chunk_overlap)
            return chunks
        except Exception as e:
            print(f"Error processing {pdf_file}: {e}")

    tasks = [process_pdf(pdf_file) for pdf_file in pdf_files]
    for f in tqdm(asyncio.as_completed(tasks), total=len(tasks)):
        chunks = await f
        all_chunks += chunks

    return all_chunks


def describe_dino_borehole_layerdata(row: pd.Series) -> Document:
    """
    Generate a description of the LayeredData object.

    Parameters
    ----------
    layerdata : LayeredData
        The LayeredData object to describe.

    Returns
    -------
    Document
        A Document object containing the description of the LayeredData.
    """
    ""
    description = f"In borehole {row['nr']}, the layer between {row['surface'] - row['top']} and {row['surface'] - row['bottom']} m NAP at location x = {row['x']} and y = {row['y']} is composed of {MainLithology5104[row['lith']]}"
    metadata = {
        "borehole_id": row["nr"],
        "x": row["x"],
        "y": row["y"],
    }
    return Document(page_content=description, metadata=metadata)


def index_documents(documents: list[Document]) -> list[Document]:
    """
    Generate unique UUIDs for each document in the list.
    """
    uuids = [str(uuid4()) for _ in range(len(documents))]
    return uuids
