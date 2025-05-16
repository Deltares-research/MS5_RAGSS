import io
import os

import pymupdf  # PyMuPDF
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor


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
        for root, dirs, files in os.walk(self.pdf_path):
            for file in files:
                if file.endswith(".pdf"):
                    self.pdf_files.append(os.path.join(root, file))

    def extract_images(self):
        """
        Extract images from all PDF files in the collection.
        """
        for pdf_file in self.pdf_files:
            self.extract_images_from_pdf(pdf_file)

    def extract_images_from_pdf(self, file_path: str):
        # create a directory for the extracted images in the destination path and name it after the PDF file
        pdf_name = os.path.splitext(os.path.basename(file_path))[0]
        pdf_dir = os.path.join(self.destination_path, pdf_name)
        self.images[pdf_name] = {}
        if not os.path.exists(pdf_dir):
            os.makedirs(pdf_dir)
        # open the file
        pdf_file = pymupdf.open(file_path)
        # iterate over PDF pages
        for page_index in range(len(pdf_file)):
            # get the page itself
            page = pdf_file.load_page(page_index)  # load the page
            image_list = page.get_images(full=True)  # get images on the page
            # printing number of images found in this page
            if image_list:
                print(
                    f"[+] Found a total of {len(image_list)} images on page {page_index}"
                )
            else:
                print("[!] No images found on page", page_index)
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
                print(f"[+] Image saved as {image_path}")
        pdf_file.close()

    def get_image_embeddings(self):
        """
        Get image embeddings for all extracted images.
        """
        # Load the CLIP model and processor
        self.model = CLIPModel.from_pretrained("openai/clip-vit-base-patch16")
        self.processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch16")

        for pdf_name, images in self.images.items():
            for image_name, image in images.items():
                # Preprocess the image; we only need pixel_values
                inputs = self.processor(images=image, return_tensors="pt", padding=True)
                with torch.no_grad():
                    # Use the vision‐only API
                    image_embeddings = self.model.get_image_features(**inputs)
                # Save the embeddings
                self.embeddings[image_name] = image_embeddings

    def from_embeddings_to_vectorstore(self):
        """
        Convert the embeddings to a vector store.
        """
        # This is a placeholder for the actual implementation
        # You can use any vector store library of your choice
        pass
