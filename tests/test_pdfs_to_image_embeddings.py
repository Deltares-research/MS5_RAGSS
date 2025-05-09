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
    pdf_processor.get_image_embeddings()
