import os
import pytest
import torch
from PIL import Image
from src.pdfs_to_image_embeddings import ImageEmbeddingsFromPdfCollection


def test_workflow():

    # Initialize the class
    pdf_processor = ImageEmbeddingsFromPdfCollection(
        pdf_path="tests/test_input",
    )

    pdf_processor.get_all_pdfs_from_path()
    pdf_processor.extract_images()

def test_extract_images_from_pdf():
    pdf_file = "tests/test_input/Heppetal_2017_Bookchapter.pdf"
    # Initialize the class
    pdf_processor = ImageEmbeddingsFromPdfCollection(
        pdf_path="tests/test_input",
    )
    pdf_processor.extract_images_from_pdf(pdf_file, zoom=2.0, small_thresh=250, merge_strategy="neighbor")