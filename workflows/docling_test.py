# "P:\11211476-ragss\database\literature_reports\Literature Hijma\Hijma papers\2010_Hijmaetal_MARGO.pdf"
# HuggingFaceTB/SmolVLM-256M-Instruct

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


def set_up_docling():
    pipeline_options = PdfPipelineOptions()
    pipeline_options.do_picture_description = True
    pipeline_options.picture_description_options = (
        smolvlm_picture_description  # <-- the model choice
    )
    pipeline_options.picture_description_options.prompt = "Describe the content of this image in detail. Include any text that is present in the image. If it is a geological cross-section, say that it is a geological cross-section."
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


def extract_pictures_pdf(pdf, converter):
    import time

    start = time.time()
    doc = converter.convert(pdf).document
    end = time.time()
    print(f"Conversion took {end - start} seconds.")
    return doc


def doc_to_picture_json(doc):
    # export doc to pickle
    with open(f"picture_exports/{doc.id}.pkl", "wb") as f:
        pickle.dump(doc, f)


def describe_figures_all_pdfs(directory):
    # find all pdfs recursively
    pdf_files = list(Path(directory).rglob("*.pdf"))
    for pdf in pdf_files:
        print(f"Found PDF: {pdf}")
        converter = set_up_docling()
        doc = extract_pictures_pdf(pdf, converter)
        doc_to_picture_json(doc)


if __name__ == "__main__":
    describe_figures_all_pdfs(
        "/p/11211476-ragss/database/literature_reports/Literature Hijma"
    )
