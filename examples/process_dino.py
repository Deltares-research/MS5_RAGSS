from pathlib import Path

from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM

from ms5_ragss.data_processing import chunk, pdf_docs, webscrape

reset_vectorstore = True  # Set to True to reset the vector store

if __name__ == "__main__":
    url_dino = "https://www.dinoloket.nl/stratigrafische-nomenclator/boven-noordzee-groep"  # Replace with the URL you want to scrape
    save_file = (
        r"p:\11211476-ragss\database\web_content\dinoloket_nomenclator_nu_pages.html"
    )

    scraper_dino = webscrape.WebScraper(
        url_dino,
        min_url_level="stratigrafische-nomenclator",
        link_keywords=["NU"],
        max_levels_down=2,
    )

    if Path(save_file).is_file():
        # Load the existing soup...
        scraper_dino.load_soups(save_file)
    else:
        # Scrape the website...
        scraper_dino.scrape(limit=None)
        scraper_dino.save_soups(save_file)

    # Parse the soup to extract (relevant) text content
    scraper_dino.parse_soups()

    # Split the document into chunks
    split_dino = chunk.chunk_text(scraper_dino.content)
    split_pdfs = pdf_docs.load_and_split_pdfs(
        [
            r"p:\11211476-ragss\database\literature_reports\books_pdf\geology_of_the_netherlands_2025.pdf"
        ]
    )
    split_docs = split_dino + split_pdfs[0]

    # Load embedding model
    embedding_model_name = (
        "intfloat/multilingual-e5-large"  # "jinaai/jina-embeddings-v3"
    )
    model_kwargs = {"device": "cpu", "trust_remote_code": True}
    embeddings = HuggingFaceEmbeddings(
        model_name=embedding_model_name, model_kwargs=model_kwargs
    )

    if Path("faiss_index_").is_dir() and not reset_vectorstore:
        # Load the existing FAISS index
        vectorstore = FAISS.load_local(
            "faiss_index_", embeddings, allow_dangerous_deserialization=True
        )
    else:
        # Create FAISS vector store
        all_text = []
        for doc in split_docs:
            all_text += doc
        vectorstore = FAISS.from_texts(all_text, embeddings)

        # Save the vector store
        vectorstore.save_local("faiss_index_")

    # Create a retriever. Search kwargs are based on trial and error, these seem to work
    # well for the current dataset.
    retriever = vectorstore.as_retriever(
        search_type="similarity_score_threshold",
        search_kwargs={"score_threshold": 0.7, "k": 16},
    )

    # Load LLM model
    llm = OllamaLLM(model="qwen3:latest", temperature=0.2, max_tokens=512)

    # Create a RetrievalQA chain using qwen3 model. Added /no_think to the system prompt
    # to avoid (time-consuming) thinking steps. Remove this line for a more thorough
    # answer and reasoned thinking steps.
    system_prompt = (
        "Je bent een geoloog die de gebruiker helpt met het beantwoorden van "
        "vragen over geologische formaties, lagen en laagpakketten in Nederland. Je hebt"
        " toegang tot een database met informatie over de stratigrafische nomenclator van "
        "de boven Noordzee-groep. Je kunt deze informatie gebruiken om vragen te beantwoorden. "
        "Als je het antwoord niet weet, zeg dan dat je het niet weet. "
        "Als je een bron gebruikt, geef dan de naam van de laag en de naam van de formaties "
        "Context: {context} "
        "/no_think"
    )
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            ("human", "{input}"),
        ]
    )
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    chain = create_retrieval_chain(retriever, question_answer_chain)

    reply = chain.invoke({"input": "Waar bestaat de formatie van Nieuwkoop uit?"})
    print("\n\n\nQ: " + reply["input"] + ":\n\nA: " + reply["answer"])
