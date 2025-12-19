import json
import pathlib
import pickle
import re

import chromadb
import urllib3
from chromadb.utils import embedding_functions
from docling.chunking import HybridChunker
from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    PdfPipelineOptions,
)
from docling.document_converter import DocumentConverter
from docling_core.transforms.chunker import HierarchicalChunker
from docling_core.transforms.chunker.hybrid_chunker import HybridChunker
from docling_core.transforms.chunker.tokenizer.base import BaseTokenizer
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from langchain.schema import HumanMessage, SystemMessage
from langchain_docling.loader import ExportType
from langchain_huggingface import HuggingFaceEmbeddings
from transformers import AutoTokenizer

from ms5_ragss.chat import ChatBot

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


class RagPreprocessDocumentsDocling:
    def __init__(self):
        pass


P_DRIVE_PDFs = r"/p/11211476-ragss"

PROMPT = """
/no_think
You will be given some context. Based on that context, answer the following questions:

1. What is the bounding box (bbox) of the cross-section figures?
2. What coordinate system is being used?

Rules:
- If the answer refers to a larger area (e.g., an entire country), return a larger bbox accordingly.
- Output only valid JSON.
- Do not include explanations, comments, or extra text.

Output format (strict):
{{ "bbox": [min_x, min_y, max_x, max_y], "EPSG": <EPSG_CODE> }}
Documents: {context}
"""


def sanitize_collection_name(name: str) -> str:
    # Keep only valid characters and ensure min length
    name = re.sub(r"[^a-zA-Z0-9._-]", "_", name)
    if len(name) < 3:
        name = f"col_{name}"
    if not re.match(r"^[a-zA-Z0-9].*[a-zA-Z0-9]$", name):
        name = f"a{name}z"
    return name


def embed_text(text, embeddings):
    embedded_texts = embeddings.embed_query(text)
    return embedded_texts


if __name__ == "__main__":
    image_results = "cross_section_figures_finer.json"
    with open(image_results, "r") as f:
        data = json.load(f)
    # copy data to cross_section_figures
    cross_section_figures = data.copy()
    # embeddings model
    embed_text_model_name = "sentence-transformers/all-MiniLM-L6-v2"
    # loop through found images and extract coordinates
    tokenizer: BaseTokenizer = HuggingFaceTokenizer(
        tokenizer=AutoTokenizer.from_pretrained(embed_text_model_name),
    )
    chunker = HybridChunker(tokenizer=tokenizer)
    print(f"{tokenizer.get_max_tokens()=}")
    embedding_model = HuggingFaceEmbeddings(model_name=embed_text_model_name)
    embedding_func = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=embed_text_model_name
    )
    client = chromadb.PersistentClient(path="./chroma_db")  # Persistent client
    chat_bot = ChatBot()
    length = len(data)
    counter = 0
    for doc_name, figures in data.items():
        print(
            f"Processing {counter} out of length {length}: {doc_name} with {len(figures)} figures"
        )
        counter += 1
        collection_name = sanitize_collection_name(doc_name)
        if collection_name in [col.name for col in client.list_collections()]:
            collection = client.get_collection(
                name=collection_name, embedding_function=embedding_func
            )
        else:
            collection = client.create_collection(
                name=collection_name, embedding_function=embedding_func
            )
        for figure_id, figure in figures.items():
            docling_pickle = figure["pkl_file"]
            full_path_pickle = pathlib.Path(P_DRIVE_PDFs) / docling_pickle
            with open(full_path_pickle, "rb") as f:
                docling_data = pickle.load(f)
            ids = []
            embeddings = []
            texts = []
            metadatas = []
            documents = []
            for i, chunk in enumerate(chunker.chunk(docling_data)):
                embedding = embed_text(chunk.text, embedding_model)
                ids.append(f"{figure_id}_chunk_{i}")
                metadatas.append(
                    {"source": doc_name, "figure_id": figure_id, "text": chunk.text}
                )
                documents.append(f"{doc_name}_{figure_id}_chunk_{i}")
                embeddings.append(embedding)
            collection.upsert(
                ids=ids, embeddings=embeddings, metadatas=metadatas, documents=documents
            )
            results = collection.query(
                query_texts=["What is the bbox or coordinates of the cross section"],
                n_results=10,
            )
            # get the context from the results
            context = " ".join([doc["text"] for doc in results["metadatas"][0]])
            prompt = PROMPT.format(context=context)
            messages = [HumanMessage(content=prompt)]
            chat_result = chat_bot.llm._generate(
                messages,
                temperature=0.8,
                max_tokens=1024,
            )
            answer = (
                chat_result.generations[0]
                .message.content.split("</think>")[-1]
                .strip()
                .replace("```", "")
                .replace("json", "")
                .strip()
            )
            # pass string to dictionary
            dictionary_answer = json.loads(answer)
            cross_section_figures[doc_name][figure_id]["location"] = dictionary_answer
    print("Finished populating ChromaDB with document chunks.")
    with open("cross_section_figures_with_coordinates.json", "w") as f:
        json.dump(cross_section_figures, f, indent=4)
