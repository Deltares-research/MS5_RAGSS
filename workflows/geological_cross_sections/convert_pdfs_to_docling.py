"""Convert PDFs to Docling documents and export picture PKLs.

This module provides small utilities for running a Docling PDF pipeline and
exporting the resulting Docling document objects to PKL files for later
processing. It focuses on figure/picture extraction workflows used for
geological cross-section datasets.

Functions:
- `configure_docling_pipeline()` -> returns a configured Docling DocumentConverter
- `convert_pdf_to_docling(pdf, converter)` -> converts a single PDF to a Docling document
- `save_docling_document(doc)` -> persist the Docling document as a PKL file
- `convert_all_pdfs_in_directory(directory)` -> discover and convert PDFs recursively

"""

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import (
    DocumentConverter,
    PdfFormatOption,
    DoclingParseV4DocumentBackend,
)
from docling.datamodel.pipeline_options import smolvlm_picture_description
from pathlib import Path
import pickle
import pathlib


def configure_docling_pipeline():
    pipeline_options = PdfPipelineOptions()
    pipeline_options.do_picture_description = True
    pipeline_options.picture_description_options = (
        smolvlm_picture_description  # <-- the model choice
    )
    pipeline_options.picture_description_options.prompt = (
        "Describe the content of this image in detail. Include any text that is present in the image. "
        "If it is a geological cross-section, say that it is a geological cross-section."
    )
    pipeline_options.images_scale = 1.0
    pipeline_options.generate_picture_images = False
    pipeline_options.do_ocr = True

    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_options=pipeline_options, backend=DoclingParseV4DocumentBackend
            )
        }
    )
    return converter


def convert_pdf_to_docling(pdf, converter):
    import time

    start = time.time()
    doc = converter.convert(pdf).document
    end = time.time()
    print(f"Conversion took {end - start} seconds.")
    return doc


def save_docling_document(doc):
    out_dir = pathlib.Path("picture_exports")
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{doc.id}.pkl", "wb") as f:
        pickle.dump(doc, f)


def convert_all_pdfs_in_directory(directory):
    pdf_files = list(Path(directory).rglob("*.pdf"))
    for pdf in pdf_files:
        print(f"Found PDF: {pdf}")
        converter = configure_docling_pipeline()
        doc = convert_pdf_to_docling(pdf, converter)
        save_docling_document(doc)


if __name__ == "__main__":
    convert_all_pdfs_in_directory(
        "/p/11211476-ragss/database/literature_reports/Literature Hijma"
    )
