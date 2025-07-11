import asyncio
from pathlib import Path

from langchain_huggingface import HuggingFaceEmbeddings

from ms5_ragss.data_processing import chunk, documents, webscrape
from ms5_ragss.data_processing.vector_store import FAISSVectorStore

if __name__ == "__main__":
    url_dino = "https://www.dinoloket.nl/stratigrafische-nomenclator/boven-noordzee-groep"  # Replace with the URL you want to scrape
    save_file = (
        r"p:\11211476-ragss\database\web_content\dinoloket_nomenclator_nu_pages.html"
    )
    vector_store_path = r"p:\11211476-ragss\vectorstores\faiss_index_dinoloket"

    scraper_dino = webscrape.WebScraper(
        url_dino,
        min_url_level="stratigrafische-nomenclator",
        link_keywords=["NU"],
        max_levels_down=2,
    )

    if Path(save_file).is_file():
        # Load the existing soup...
        print("\nLoading existing soup from file...")
        scraper_dino.load_soups(save_file)
    else:
        # Scrape the website...
        print("\nScraping the website...")
        scraper_dino.scrape(limit=None)
        scraper_dino.save_soups(save_file)

    # Parse the soup to extract (relevant) text content
    scraper_dino.parse_soups()

    # Split the document into chunks
    print("\nLoading and splitting web pages...")
    split_web_docs = chunk.chunk_text(scraper_dino.content, source="dinoloket")
    doc_ids = documents.index_documents(split_web_docs)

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
        documents=split_web_docs, ids=doc_ids
    )
    result = asyncio.run(vector_store_coroutine)

    # Save the vector store
    print("\nSaving the FAISS vector store...")
    vector_store.save_local(vector_store_path)
