import io
import os
import pathlib

import faiss
import numpy as np
import pymupdf  # PyMuPDF
import torch
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from PIL import Image
from transformers import (
    BlipForConditionalGeneration,
    BlipProcessor,
    CLIPModel,
    CLIPProcessor,
    pipeline,
)

# Option A: Using the transformers pipeline (simplest)
_captioner = pipeline(
    task="image-to-text",
    model="Salesforce/blip-image-captioning-large",
)


class ImageEmbeddingsFromPdfCollection:
    def __init__(self, pdf_path: str, destination_path: str = None):
        self.pdf_path = pdf_path
        self.pdf_files = []
        self.destination_path = (
            destination_path
            if destination_path
            else os.path.join(pdf_path, "extracted_images")
        )
        if not os.path.exists(self.destination_path):
            os.makedirs(self.destination_path)
        self.images = {}
        self.embeddings = {}

    def get_all_pdfs_from_path(self):
        """
        Get all PDF files from the specified path.
        """

        self.pdf_files = list(pathlib.Path(self.pdf_path).rglob("*.pdf"))


    def extract_images(self):
        """
        Extract images from all PDF files in the collection.
        """
        for pdf_file in self.pdf_files:
            self.extract_images_from_pdf(pdf_file)

    def extract_images_from_pdf(self, file_path: pathlib.Path):
        # create a directory for the extracted images in the destination path and name it after the PDF file
        new_path = file_path.parts
        # get all paths exept the base one so that we copy images in a similar structure
        old_path = pathlib.Path(self.pdf_path).parts
        # collect only the new path that is not the base path via reverse intersection
        # remove .pdf from new_path
        new_path_update = []
        for part in new_path:
            if part.endswith('.pdf'):
                part = part[:-4]  # remove .pdf extension
            new_path_update.append(part)
        new_path = new_path_update
        extra_path = set(new_path) - set(old_path)
        # remoev .pdf extension from the file name
        # extra path as path and not as a list
        extra_path = str(os.path.join(*extra_path))
        pdf_dir = os.path.join(self.destination_path, extra_path)
        # get the PDF file name without extension
        pdf_name = file_path.stem
        self.images[pdf_name] = {}
        if not os.path.exists(pdf_dir):
            os.makedirs(pdf_dir)
        # open the file
        try:
            pdf_file = pymupdf.open(file_path)
        except Exception as e:
            print(f"Error opening PDF file {file_path}: {e}")
            return
        # iterate over PDF pages
        for page_index in range(len(pdf_file)):
            # get the page itself
            page = pdf_file.load_page(page_index)  # load the page
            image_list = page.get_images(full=True)  # get images on the page
            for image_index, img in enumerate(image_list, start=1):
                # get the XREF of the image
                xref = img[0]
                # extract the image bytes
                base_image = pdf_file.extract_image(xref)
                image_bytes = base_image["image"]
                # get the image extension
                image_ext = base_image["ext"]
                # save the image
                image_name = f"image{page_index+1}_{image_index}.{image_ext}"
                image_path = os.path.join(pdf_dir, image_name)
                with open(image_path, "wb") as image_file:
                    image_file.write(image_bytes)
                # save the image in memory
                self.images[pdf_name][image_name] = Image.open(io.BytesIO(image_bytes))
        pdf_file.close()


