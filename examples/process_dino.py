from pathlib import Path

from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM

from ms5_ragss.data_processing import chunk, webscrape

if __name__ == "__main__":
    url_dino = "https://www.dinoloket.nl/stratigrafische-nomenclator/boven-noordzee-groep"  # Replace with the URL you want to scrape
    save_file = r"p:\11211476-ragss\database\web_content\dinoloket_nomenclator_nu_pages.html"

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
    split_docs = chunk.chunk_text(scraper_dino.content, 1000, 250)

    # Load embedding model
    embedding_model_name = "intfloat/multilingual-e5-large"
    model_kwargs = {"device": "cpu"}
    embeddings = HuggingFaceEmbeddings(
        model_name=embedding_model_name, model_kwargs=model_kwargs
    )

    if Path("faiss_index_").is_dir():
        # Load the existing FAISS index
        persisted_vectorstore = FAISS.load_local(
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

    # Create a retriever
    retriever = persisted_vectorstore.as_retriever(k=6)

    # Load LLM model
    llm = OllamaLLM(model="llama3.2:latest", temperature=0.1, max_tokens=512)

    # Create a RetrievalQA chain using llama3.2
    system_prompt = (
        "Je bent een geoloog die de gebruiker helpt met het beantwoorden van "
        "vragen over geologische formaties, lagen en laagpakketten in Nederland. Je hebt"
        " toegang tot een database met informatie over de stratigrafische nomenclator van "
        "de boven Noordzee-groep. Je kunt deze informatie gebruiken om vragen te beantwoorden. "
        "Als je het antwoord niet weet, zeg dan dat je het niet weet. "
        "Als je een bron gebruikt, geef dan de naam van de laag en de naam van de formaties " 
        "Context: {context}"
    )
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            ("human", "{input}"),
        ]
    )
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    chain = create_retrieval_chain(retriever, question_answer_chain)

    reply = chain.invoke({"input": "Uit welk materiaal bestaat de Formatie van Beegden vooral?"})
    print('\n\n\nQ: ' + reply['input'] + ':\n\nA: ' + reply['answer'])
