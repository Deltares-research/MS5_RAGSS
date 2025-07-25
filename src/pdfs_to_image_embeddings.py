import io
import os

import fitz  
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor
from functools import reduce
import itertools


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
        self.debug = True  # Set to True for debugging purposes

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

    def extract_images_from_pdf(self,
                                file_path: str,
                                zoom: float = 2.0,
                                small_thresh: int = 250,
                                merge_strategy: str = "neighbor"):
        """
        Extract images from PDF; small images (< small_thresh) get merged before rendering.

        merge_strategy: 
          - "global": merge all small‐image bboxes into one region
          - "neighbor": merge only those small bboxes that touch/overlap
        """
        pdf_name = os.path.splitext(os.path.basename(file_path))[0]
        pdf_dir  = os.path.join(self.destination_path, pdf_name)
        os.makedirs(pdf_dir, exist_ok=True)
        self.images[pdf_name] = {}

        doc = fitz.open(file_path)
        mat = fitz.Matrix(zoom, zoom)

        for pno, page in enumerate(doc, start=1):
            img_list = page.get_images(full=True)
            print(f"[+] Page {pno}: {len(img_list)} image objects found")

            # 1) Collect small‐image bboxes
            small_rects = []
            for img in img_list:
                _, _, w, h, *_ = img
                if w < small_thresh or h < small_thresh or len(img) > 3:
                    small_rects.append(page.get_image_bbox(img))

            # 2) Decide how to merge
            merged_regions = []
            if small_rects:
                if merge_strategy == "global":
                    # one big union of all rects
                    global_rect = reduce(lambda a,b: a | b, small_rects)
                    merged_regions = [global_rect]
                else:
                    # neighbor‐based clustering
                    clusters = []

                    for r in small_rects:
                        placed = False
                        for cluster in clusters:
                            # buffer r to check for intersection
                            if r.is_empty:
                                continue
                            r_buffered = r
                            # buffer manually
                            buffer = 10
                            r_buffered = fitz.Rect(r.x0 - buffer, r.y0 - buffer, r.x1 + buffer, r.y1 + buffer)
                            if r_buffered.is_empty:
                                continue
                            # check if r_buffered intersects with any rect of the small rects except itself
                            intersection_bundle = [c for c in small_rects if not c.is_empty and c != r]
                            if any(r_buffered.intersects(c) or c.intersects(r_buffered) for c in intersection_bundle):
                                cluster.append(r)
                                placed = True
                                break
                            if self.debug:
                                import matplotlib.pyplot as plt
                                fig, ax = plt.subplots()
                                ax.add_patch(plt.Rectangle((r_buffered.x0, r_buffered.y0), r_buffered.width, r_buffered.height, fill=None, edgecolor='red'))
                                for c in intersection_bundle:
                                    ax.add_patch(plt.Rectangle((c.x0, c.y0), c.width, c.height, fill=None))
                                ax.set_xlim(0, page.rect.width)
                                ax.set_ylim(0, page.rect.height)
                                ax.set_title(f"Buffered Rect on Page {pno}")
                                plt.show()
                        if not placed:
                            clusters.append([r])
                    # now union each cluster
                    merged_regions = [reduce(lambda a,b: a | b, cl) for cl in clusters]

            # 3) Render merged regions
            for idx, rect in enumerate(merged_regions, start=1):
                pix     = page.get_pixmap(matrix=mat, clip=rect, alpha=False)
                out_name= f"page{pno:03d}_merged{idx:02d}.png"
                out_path= os.path.join(pdf_dir, out_name)
                pix.save(out_path)
                print(f"[+] Merged & saved region #{idx} to {out_path}")
                self.images[pdf_name][out_name] = Image.open(out_path)

        doc.close()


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
