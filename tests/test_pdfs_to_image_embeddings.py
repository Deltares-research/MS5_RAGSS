import pytest

from ms5_ragss.data_processing.pdfs_to_image_embeddings import ImageEmbeddingsFromPdfCollection


def test_workflow():

    # Initialize the class
    pdf_processor = ImageEmbeddingsFromPdfCollection(
        pdf_path="P:/11211476-ragss/database/literature_reports/Literature Hijma",
        destination_path="P:/11211476-ragss/image_database"
    )

    pdf_processor.get_all_pdfs_from_path()
    print(f"Found {len(pdf_processor.pdf_files)} PDF files.")
    pdf_processor.extract_images()
    print(f"Extracted images from {len(pdf_processor.pdf_files)} PDF files.")
