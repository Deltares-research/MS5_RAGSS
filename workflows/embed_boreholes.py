import asyncio
from pathlib import Path

import geost
from langchain_huggingface import HuggingFaceEmbeddings

from ms5_ragss.data_processing import chunk, documents
from ms5_ragss.data_processing.vector_store import FAISSVectorStore

if __name__ == "__main__":
    boreholes_file = Path(
        r"c:\Users\onselen\Lokale data\DINO extractie Noordzee\DINO_Extractie_20240815.parquet"
    )
    vector_store_path = (
        r"p:\11211476-ragss\vectorstores\faiss_index_boreholes_smalltest"
    )

    # Load and split the boreholes data
    print("\nLoading and splitting boreholes data...")
    boreholes = geost.read_borehole_table(boreholes_file)
    boreholes = boreholes.select_within_bbox(80000, 449000, 81000, 450000)

    # Simplest solution: convert borehole table to a string as is
    print("\nConverting boreholes data to indexed documents...")
    boreholes_documents = boreholes.data.df.apply(
        lambda row: documents.describe_dino_borehole_layerdata(row), axis=1
    ).tolist()
    borehole_documents_ids = documents.index_documents(boreholes_documents)

    # Load embedding model
    embedding_model_name = (
        "intfloat/multilingual-e5-large"  # "Qwen/Qwen3-Embedding-0.6B"
    )
    model_kwargs = {"device": "cpu", "trust_remote_code": False}
    embeddings = HuggingFaceEmbeddings(
        model_name=embedding_model_name, model_kwargs=model_kwargs, show_progress=True
    )

    print("\nEmbedding documents and adding vectors to FAISS vector store...")
    vector_store = FAISSVectorStore(embeddings)
    vector_store_coroutine = vector_store.aadd_documents(
        documents=boreholes_documents, ids=borehole_documents_ids
    )
    result = asyncio.run(vector_store_coroutine)

    # Save the vector store
    print("\nSaving the FAISS vector store...")
    vector_store.save_local(vector_store_path)
