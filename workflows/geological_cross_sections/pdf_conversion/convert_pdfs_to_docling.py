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

import json
import pathlib
import pickle
from pathlib import Path

import requests
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    PdfPipelineOptions,
    granite_picture_description,
    smolvlm_picture_description,
)
from docling.document_converter import (
    DoclingParseDocumentBackend,
    DocumentConverter,
    PdfFormatOption,
)
from docling.exceptions import ConversionError

def configure_docling_pipeline():
    pipeline_options = PdfPipelineOptions()
    pipeline_options.do_picture_description = True
    pipeline_options.picture_description_options = (
        granite_picture_description  # <-- the model choice
    )
    pipeline_options.picture_description_options.generation_config = {
        "max_new_tokens": 1024,  # Increase this from the default 200 to accommodate your full dictionary
        "do_sample": False,  # Keeps the output deterministic/factual
    }
    pipeline_options.picture_description_options.prompt = (
        "Describe the content of this image in detail. Include any text that is present in the image. "
        "Also include the type of plot the image is (map, photo, diagram, cross-section etc..). "
        "Does the image have axis and/or a legend. "
        "Answer these questions STRICTLY in the following JSON dictionary format and do not include any other conversational text: "
        '{"general_description":"", "type":"", "axis":bool, "legend":bool, "text_in_plot":""}'
    )
    pipeline_options.images_scale = 1.0
    pipeline_options.generate_picture_images = False
    pipeline_options.do_ocr = True
    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_options=pipeline_options, backend=DoclingParseDocumentBackend
            )
        }
    )
    return converter

def convert_pdf_to_docling(pdf, converter):
    import time
    start = time.time()
    try:
        doc = converter.convert(pdf).document
    except ConversionError as e:
        print(f"Error converting {pdf}: {e}")
        return None
    end = time.time()
    print(f"Conversion took {end - start} seconds.")
    return doc

def save_docling_document(doc, out_dir=Path("converted_docs")):
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{doc.name}.pkl", "wb") as f:
        pickle.dump(doc, f)
    with open(out_dir / f"{doc.name}.md", "w", encoding="utf-8") as f:
        f.write(doc.export_to_markdown())

def convert_all_pdfs_in_directory(directory, output_dir):
    error_log = []
    pdf_files = list(Path(directory).rglob("*.pdf"))
    print(f"Found {len(pdf_files)} PDF files in {directory}.")
    counter = 0
    for pdf in pdf_files:
        counter += 1
        # check if the pdf has already been converted by looking for a corresponding PKL file
        expected_pkl = output_dir / f"{pdf.stem}.pkl"
        expected_md = output_dir / f"{pdf.stem}.md"
        if expected_pkl.exists() and expected_md.exists():
            print(f"Already converted {pdf}, skipping.")
            continue
        print(f"Found PDF: {pdf} : {counter} out of {len(pdf_files)}")
        converter = configure_docling_pipeline()
        doc = convert_pdf_to_docling(pdf, converter)
        if doc is not None:
            save_docling_document(doc, out_dir=output_dir)
        else:
            print(f"Failed to convert {pdf}.")
            error_log.append(pdf)
    return error_log

def download_and_save_pdfs(title_list, url, path_to_save):
    for title in title_list:
        # get the pdf from the url
        response = requests.get(f"{url}/{title}")
        # save to path_to_save with the same name as title
        with open(f"{path_to_save}/{title}", "wb") as f:
            f.write(response.content)

if __name__ == "__main__":
    p_drive = r"/p/11212711-ragsms5"
    path_generic = p_drive + r"/finegrained_cross_sections/docs"
    out_dir = Path(p_drive) / "finegrained_cross_sections" / "docling"
    error_log = convert_all_pdfs_in_directory(path_generic, output_dir=out_dir)
    if error_log:
        print("The following PDFs failed to convert:")
        for pdf in error_log:
            print(pdf)
