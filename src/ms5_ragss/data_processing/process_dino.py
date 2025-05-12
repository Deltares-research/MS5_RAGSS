from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from ms5_ragss.data_processing import chunk, webscrape

if __name__ == "__main__":
    url_dino = "https://www.dinoloket.nl/stratigrafische-nomenclator/boven-noordzee-groep"  # Replace with the URL you want to scrape

    scraper_dino = webscrape.WebScraper(
        url_dino,
        min_url_level="stratigrafische-nomenclator",
        link_keywords=["NU"],
        max_levels_down=2,
    )
    scraper_dino.scrape(limit=3)
    scraper_dino.parse_soups()
    scraper_dino.content

    # Split the document into chunks
    split_docs = chunk.chunk_text(scraper_dino.content, 200, 100)
    print(1)

    # Load embedding model
    embedding_model_name = "sentence-transformers/all-mpnet-base-v2"
    model_kwargs = {"device": "cpu"}
    embeddings = HuggingFaceEmbeddings(
        model_name=embedding_model_name, model_kwargs=model_kwargs
    )

    # Create FAISS vector store
    all_text = []
    for doc in split_docs:
        all_text += doc
    vectorstore = FAISS.from_texts(all_text, embeddings)

    # Save and reload the vector store
    vectorstore.save_local("faiss_index_")
    persisted_vectorstore = FAISS.load_local(
        "faiss_index_", embeddings, allow_dangerous_deserialization=True
    )

    # Create a retriever
    retriever = persisted_vectorstore.as_retriever(
        search_type="mmr"
    )
