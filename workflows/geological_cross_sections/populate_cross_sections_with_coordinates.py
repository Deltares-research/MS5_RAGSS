"""Populate cross-section figures with coordinates using Docling + ChromaDB.

This module extracts text chunks from Docling PKL documents for each figure,
indexes them in ChromaDB, asks an LLM to infer the bounding box and EPSG
coordinate system for the cross-section figure, and writes the enriched
metadata back to a JSON file.

"""

import json
import pathlib
import pickle
import re

import chromadb
import urllib3
from chromadb.utils import embedding_functions
from docling_core.transforms.chunker.hybrid_chunker import HybridChunker
from docling_core.transforms.chunker.tokenizer.base import BaseTokenizer
from docling_core.transforms.chunker.tokenizer.huggingface import (
    HuggingFaceTokenizer,
)

try:
    from langchain_core.messages import HumanMessage
except ImportError:
    from langchain.schema import HumanMessage
from langchain_huggingface import HuggingFaceEmbeddings
from transformers import AutoTokenizer

from ms5_ragss.chat import ChatBot

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


P_DRIVE_PDFs = r"P:\11211476-ragss"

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
    """Return a safe collection name for ChromaDB from a document name."""
    name = re.sub(r"[^a-zA-Z0-9._-]", "_", name)
    if len(name) < 3:
        name = f"col_{name}"
    if not re.match(r"^[a-zA-Z0-9].*[a-zA-Z0-9]$", name):
        name = f"a{name}z"
    return name


def embed_text(text, embeddings):
    return embeddings.embed_query(text)


def configure_tokenizer_and_chunker(embed_model_name: str):
    """
    Configure a HuggingFace tokenizer and a HybridChunker for document chunking.
    Args:
    - embed_model_name (str): The name of the HuggingFace model to use for tokenization.
    Returns:
    - tokenizer: An instance of HuggingFaceTokenizer.
    - chunker: An instance of HybridChunker using the configured tokenizer.
    """
    tokenizer: BaseTokenizer = HuggingFaceTokenizer(
        tokenizer=AutoTokenizer.from_pretrained(embed_model_name),
    )
    chunker = HybridChunker(tokenizer=tokenizer)
    return tokenizer, chunker


def configure_embedding_models(embed_model_name: str):
    """
    Configure HuggingFace embedding models for document embedding.

    Args:
    - embed_model_name (str): The name of the HuggingFace model to use for embeddings.

    Returns:
    - embedding_model: An instance of HuggingFaceEmbeddings.
    - embedding_func: An instance of SentenceTransformerEmbeddingFunction.
    """
    embedding_model = HuggingFaceEmbeddings(model_name=embed_model_name)
    embedding_func = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=embed_model_name
    )
    return embedding_model, embedding_func


def get_chroma_client(path: str = "./chroma_db"):
    """Initialize and return a ChromaDB client instance.
    Args:
    - path (str): The file system path where the ChromaDB database will be stored.
    Returns:
    - client: An instance of chromadb.PersistentClient connected to the specified path.
    """
    return chromadb.PersistentClient(path=path)


def parse_llm_bbox_response(chat_result) -> dict:
    """
    Extract JSON payload from LLM response and parse it.

    The function strips thinking tags and code fences used in responses.
    Returns a dictionary parsed from JSON.
    """
    try:
        raw = chat_result.generations[0].message.content
        text = raw.split("</think>")[-1].strip()
        text = text.replace("```", "").replace("json", "").strip()
        return json.loads(text)
    except Exception as e:
        raise ValueError(f"Failed to parse LLM response: {e}")


def process_figure_collection(
    doc_name,
    figures,
    chunker,
    embedding_model,
    embedding_func,
    client,
    chat_bot,
    prompt_template=PROMPT,
):
    """
    Process all figures for a single document and return updated figure metadata.

    This function will create/get a ChromaDB collection, chunk the Docling
    pickle, upsert embeddings, query the collection to retrieve context, ask
    the LLM for bbox+EPSG, and attach the returned location to the figure
    metadata.
    """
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
        docling_pickle = figure.get("pkl_file")
        # rename picture_exports to docling_exports in the path
        docling_pickle = docling_pickle.replace("picture_exports", "docling_exports")
        full_path_pickle = pathlib.Path(P_DRIVE_PDFs) / docling_pickle
        with open(full_path_pickle, "rb") as f:
            docling_data = pickle.load(f)

        ids, embeddings, metadatas, documents = [], [], [], []
        for i, chunk in enumerate(chunker.chunk(docling_data)):
            emb = embed_text(chunk.text, embedding_model)
            ids.append(f"{figure_id}_chunk_{i}")
            metadatas.append(
                {"source": doc_name, "figure_id": figure_id, "text": chunk.text}
            )
            documents.append(f"{doc_name}_{figure_id}_chunk_{i}")
            embeddings.append(emb)

        if ids:
            collection.upsert(
                ids=ids, embeddings=embeddings, metadatas=metadatas, documents=documents
            )

        results = collection.query(
            query_texts=["What is the bbox or coordinates of the cross section"],
            n_results=10,
        )
        context = " ".join([doc["text"] for doc in results["metadatas"][0]])
        prompt = prompt_template.format(context=context)
        messages = [HumanMessage(content=prompt)]
        chat_result = chat_bot.llm._generate(messages, temperature=0.8, max_tokens=1024)
        bbox_info = parse_llm_bbox_response(chat_result)
        figures[figure_id]["location"] = bbox_info

    return figures


def main(
    input_json: str = "cross_section_figures_finer.json",
    output_json: str = "cross_section_figures_with_coordinates.json",
):
    with open(input_json, "r") as f:
        data = json.load(f)

    cross_section_figures = data.copy()

    embed_text_model_name = "sentence-transformers/all-MiniLM-L6-v2"
    tokenizer, chunker = configure_tokenizer_and_chunker(embed_text_model_name)
    print(
        f"Tokenizer max tokens: {getattr(tokenizer, 'get_max_tokens', lambda: 'unknown')()}"
    )

    embedding_model, embedding_func = configure_embedding_models(embed_text_model_name)
    client = get_chroma_client(path="./chroma_db")
    chat_bot = ChatBot()

    total = len(data)
    for idx, (doc_name, figures) in enumerate(data.items(), start=1):
        print(f"Processing {idx}/{total}: {doc_name} with {len(figures)} figures")
        updated = process_figure_collection(
            doc_name,
            figures,
            chunker,
            embedding_model,
            embedding_func,
            client,
            chat_bot,
        )
        cross_section_figures[doc_name] = updated

    print("Finished populating ChromaDB with document chunks.")
    with open(output_json, "w") as f:
        json.dump(cross_section_figures, f, indent=4)


if __name__ == "__main__":
    p_drive = pathlib.Path(r"P:\11211476-ragss\database_geological_cross_sections")
    input_json = p_drive / "cross_section_figures_finer.json"
    output_json = p_drive / "cross_section_figures_with_coordinates.json"
    main(input_json=str(input_json), output_json=str(output_json))
