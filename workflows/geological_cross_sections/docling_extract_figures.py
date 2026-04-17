"""
Extract figures and metadata from Docling PKL exports for geological cross-sections.

This module processes Docling-generated PKL files (Docling document objects), extracts
figure-level metadata (captions, annotations, bounding boxes, page numbers, source PDF
location and original PKL path), optionally crops and saves figure images from the
original PDF using PyMuPDF, and aggregates the results to a JSON-serializable database.

Key functions:

find_pdf_in_dir(directory, pdf_name): locate the original PDF for a document.
get_figures_from_document(data, global_figures, pkl_file, plot=False): extract figures for one Docling document.
find_and_loop_over_pkl_files(directory_pickles): iterate PKL files and collect all figures.
extract_figure_from_bbox(pdf_path, page_num, bbox_dict, out_path, dpi=300): crop and save an image from a PDF page.

Inputs:

Docling PKL files containing Docling document objects with pictures, texts, and provenance.
Original PDFs reachable under the configured P_DRIVE_PDFs root (update this constant as needed).

Outputs:

A nested dict mapping document names to figure metadata (saved as all_figures.json when run).
Optional extracted PNG images when plot=True or extract_figure_from_bbox is called.
"""

import json
import pathlib
import pickle

import fitz  # PyMuPDF
import matplotlib.pyplot as plt
from langchain_docling import DoclingLoader
from typing import Iterable
from pathlib import Path

P_DRIVE_PDFs = "/p/11211476-ragss/database/literature_reports/Literature Hijma"


def find_pdf_path(directory, pdf_name):
    """
    Search for a PDF file in the specified directory matching the given name.
    Args:
        directory (str): The root directory to search within.
        pdf_name (str): The base name of the PDF file to find (without .pdf extension).
    Returns:
        str or None: The full path to the found PDF file, or None if not found.
    """
    search = sorted(pathlib.Path(directory).rglob(f"{pdf_name}.pdf"))
    if search:
        return search[0]
    return None


def _find_pdf_with_fallback(
    primary_dir: str, pdf_name: str, pkl_file: pathlib.Path
) -> str:
    """
    Find the PDF for a document, falling back to the PKL file's own directory tree
    when the primary P-drive root does not contain it (e.g. test subsets).
    Returns the path as a string, or the empty string if not found.
    """
    path = find_pdf_path(primary_dir, pdf_name)
    if path is not None:
        return str(path)
    # Fallback: search upward from the PKL directory
    path = find_pdf_path(str(pkl_file.parent), pdf_name)
    if path is not None:
        return str(path)
    return ""


def extract_figures_from_document(data, global_figures, pkl_file, plot=False):
    """
    Extract figure metadata and optionally images from a Docling document object.

    Args:
        data: Docling document object loaded from a PKL file.
        global_figures: dict to accumulate results across documents.
        pkl_file: path to the original PKL file (for reference in metadata).
        plot: if True, also extract and save figure images from the original PDF.

    Returns:
        Updated global_figures dict with entries for the current document.
    """
    global_figures[data.name] = {}
    document_location = _find_pdf_with_fallback(
        P_DRIVE_PDFs, data.name, pathlib.Path(pkl_file)
    )
    for picture_item in data.pictures:
        if not picture_item.prov:
            continue
        # Resolve caption text (may be absent for figures without a caption)
        if picture_item.captions:
            indx_text_caption = int(picture_item.captions[0].cref.split("/")[-1])
            caption_text = data.texts[indx_text_caption].orig
        else:
            caption_text = ""
        # Resolve VLM/annotation description: new format uses meta.description.text,
        # old format uses annotations[0].text
        description_text = ""
        try:
            description_text = picture_item.meta.description.text or ""
        except AttributeError:
            pass
        if not description_text and picture_item.annotations:
            description_text = picture_item.annotations[0].text or ""
        global_figures[data.name][picture_item.self_ref] = {}
        bbox_as_dict = json.loads(
            json.dumps(
                picture_item.prov[0].bbox,
                default=lambda o: getattr(o, "__dict__", str(o)),
            )
        )
        global_figures[data.name][picture_item.self_ref]["caption"] = caption_text
        global_figures[data.name][picture_item.self_ref][
            "annotation"
        ] = description_text
        # page_no_0based: 0-indexed page number (Docling prov is 1-based, subtract 1).
        # All downstream scripts (reannotate_figures_vlm, collect_cross_section_figures,
        # geolocate_cross_sections) must use this field directly with fitz.open(pdf)[page_no_0based].
        global_figures[data.name][picture_item.self_ref]["page_no_0based"] = (
            picture_item.prov[0].page_no - 1
        )
        global_figures[data.name][picture_item.self_ref]["bbox"] = bbox_as_dict
        global_figures[data.name][picture_item.self_ref][
            "document_location"
        ] = document_location
        global_figures[data.name][picture_item.self_ref]["pkl_file"] = str(pkl_file)
        if plot:
            extract_figure_from_bbox(
                global_figures[data.name][picture_item.self_ref]["document_location"],
                global_figures[data.name][picture_item.self_ref]["page_no_0based"],
                global_figures[data.name][picture_item.self_ref]["bbox"],
                f"extracted_{data.name}_{picture_item.self_ref}.png",
            )
    return global_figures


def collect_figures_from_docling_pickles(directory_pickles):
    """
    Iterate over Docling PKL files in a directory, extract figure metadata and optionally images.
    Args:
        directory_pickles (str): Path to the directory containing Docling PKL files.
    Returns:
        dict: A nested dictionary mapping document names to figure metadata.
    """
    pkl_files = sorted(pathlib.Path(directory_pickles).glob("*.pkl"))
    global_figures = {}
    len_pkl_files = len(pkl_files)
    counter = 0
    for pkl_file in pkl_files:
        with open(pkl_file, "rb") as f:
            data = pickle.load(f)
            counter += 1
            print(
                f"Processing {counter}/{len_pkl_files}: {data.name} processing {len(data.pictures)} pictures"
            )
            global_figures = extract_figures_from_document(
                data, global_figures, pkl_file, plot=False
            )
    return global_figures


def extract_figure_from_bbox(pdf_path, page_num, bbox_dict, out_path, dpi=300):
    """
    Extract a figure from PDF using Docling-style bbox.

    Args:
        pdf_path (str): Path to the PDF.
        page_num (int): Page index (0-based).
        bbox_dict (dict): {'l': left, 't': top, 'r': right, 'b': bottom, 'coord_origin': 'BOTTOMLEFT' or 'TOPLEFT'}.
        out_path (str): Output image file path.
        dpi (int): Rendering resolution.
    """
    doc = fitz.open(pdf_path)
    page = doc[page_num]

    # Page height needed if coords are TOPLEFT
    page_height = page.rect.height

    if str(bbox_dict["coord_origin"]).endswith("BOTTOMLEFT"):
        # Convert top-left coords to bottom-left coords
        bbox = (
            bbox_dict["l"],
            page_height - bbox_dict["t"],
            bbox_dict["r"],
            page_height - bbox_dict["b"],
        )
    else:
        # Already bottom-left coords
        bbox = (bbox_dict["l"], bbox_dict["b"], bbox_dict["r"], bbox_dict["t"])

    rect = fitz.Rect(bbox)
    pix = page.get_pixmap(clip=rect, dpi=dpi)
    # if path does not exist, create it
    out_dir = pathlib.Path(out_path).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    pix.save(out_path)

    return out_path


def write_ndjson(objects, path) -> None:
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf8") as fh:
        for key in objects.keys():
            fh.write(json.dumps({key: objects[key]}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    directory = r"P:\11212711-ragsms5\docs_from_kennisbank\fab_test_subset"
    figures = collect_figures_from_docling_pickles(directory)
    write_ndjson(
        figures,
        pathlib.Path(
            r"P:\11212711-ragsms5\docs_from_kennisbank\fab_test_subset\figures\all_figures.ndjson"
        ),
    )
