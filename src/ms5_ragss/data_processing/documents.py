import asyncio
from uuid import uuid4

import numpy as np
import pandas as pd
import xarray as xr
from geost.bro.bro_geotop import Lithology, StratGeotop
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


def describe_borehole_layerdata(row: pd.Series, borehole_type: str) -> Document:
    """
    Generate a description of rows from LayeredData objects.

    Parameters
    ----------
    layerdata : LayeredData
        The LayeredData object to describe.
    borehole_type : str
        The type of the borehole (e.g., "dino", "BHR-GT", "BHR-G").

    Returns
    -------
    Document
        A Document object containing the description of the LayeredData.
    """
    if borehole_type == "dino":
        description = f"In borehole {row["nr"]}, the layer between {row["surface"] - row["top"]} and {row["surface"] - row["bottom"]} m NAP at location x = {row['x']} and y = {row['y']} is composed of {MainLithology5104[row["lith"]]}"
    elif borehole_type == "BHR-GT":
        description = f"In borehole {row["nr"]}, the layer between {row["surface"] - row["top"]} and {row["surface"] - row["bottom"]} m NAP at location x = {row['x']} and y = {row['y']} is composed of {row["geotechnicalSoilName"]}"
    elif borehole_type == "BHR-G":
        description = f"In borehole {row["nr"]}, the layer between {row["surface"] - row["top"]} and {row["surface"] - row["bottom"]} m NAP at location x = {row['x']} and y = {row['y']} is composed of {row["soilNameNEN5104"]}"
    else:
        raise NotImplementedError("Cannot describe this borehole type yet")

    metadata = {
        "borehole_id": row["nr"],
        "x": row["x"],
        "y": row["y"],
    }
    return Document(page_content=description, metadata=metadata)


def describe_geotop_stack(stack_data: xr.DataArray) -> Document:
    """
    Describe the GeoTOP stack data.

    Parameters
    ----------
    stack_data : xr.DataArray
        The GeoTOP stack data.

    Returns
    -------
    Document
        A Document object containing the stratigraphic context and lithological context.
    """
    strat_dict = StratGeotop.to_dict("value")
    lith_dict = Lithology.to_dict("value")
    strat_data = stack_data["strat"][np.isfinite(stack_data["strat"])].values[::-1]
    lith_data = stack_data["lithok"][np.isfinite(stack_data["lithok"])].values[::-1]
    strat_sequence = [strat_dict[val] for val in pd.unique(strat_data)]
    lith_sequence = [lith_dict[val] for val in pd.unique(lith_data)]

    strat_context = (
        "The GeoTOP geological model describes the following sequence of geological formations at this location: "
        + ", ".join(strat_sequence)
    )
    lith_context = (
        "The GeoTOP geological model describes the following lithologies at this location: "
        + ", ".join(lith_sequence)
    )

    metadata = {
        "x": stack_data["x"].values,
        "y": stack_data["y"].values,
    } | stack_data.ds.attrs

    geotop_context = Document(
        page_content=strat_context + "\n" + lith_context,
        metadata=metadata,
    )

    return geotop_context


def index_documents(documents: list[Document]) -> list[Document]:
    """
    Generate unique UUIDs for each document in the list.
    """
    uuids = [str(uuid4()) for _ in range(len(documents))]
    return uuids
