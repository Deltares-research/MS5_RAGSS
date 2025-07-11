import asyncio
from pathlib import Path

from langchain_huggingface import HuggingFaceEmbeddings

from ms5_ragss.data_processing import documents
from ms5_ragss.data_processing.vector_store import FAISSVectorStore

if __name__ == "__main__":
    pdf_folder = Path(
        r"p:\11211476-ragss\database\literature_reports\Literature Hijma\Hijma papers"
    )
    vector_store_path = r"p:\11211476-ragss\vectorstores\faiss_index_test"

    # Load and split all PDF files in the specified folder
    print("\nLoading and splitting PDF files...")
    pdfs = list(pdf_folder.rglob("*.pdf"))
    split_pdfs = documents.async_load_and_split_pdfs(pdfs)
    doc_ids = documents.index_documents(split_pdfs)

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
        documents=split_pdfs, ids=doc_ids
    )
    result = asyncio.run(vector_store_coroutine)

    # Save the vector store
    print("\nSaving the FAISS vector store...")
    vector_store.save_local(vector_store_path)
