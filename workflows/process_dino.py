import asyncio
from pathlib import Path

from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM

from ms5_ragss.data_processing import chunk, documents, webscrape
from ms5_ragss.data_processing.vector_store import FAISSVectorStore

reset_vectorstore = False  # Set to True to reset the vector store

if __name__ == "__main__":
    url_dino = "https://www.dinoloket.nl/stratigrafische-nomenclator/boven-noordzee-groep"  # Replace with the URL you want to scrape
    save_file = (
        r"p:\11211476-ragss\database\web_content\dinoloket_nomenclator_nu_pages.html"
    )

    # scraper_dino = webscrape.WebScraper(
    #     url_dino,
    #     min_url_level="stratigrafische-nomenclator",
    #     link_keywords=["NU"],
    #     max_levels_down=2,
    # )

    # if Path(save_file).is_file():
    #     # Load the existing soup...
    #     scraper_dino.load_soups(save_file)
    # else:
    #     # Scrape the website...
    #     scraper_dino.scrape(limit=None)
    #     scraper_dino.save_soups(save_file)

    # # Parse the soup to extract (relevant) text content
    # scraper_dino.parse_soups()

    # # Split the document into chunks
    # split_dino = chunk.chunk_text(scraper_dino.content, source="dinoloket")
    # split_pdfs = documents.load_and_split_pdfs(
    #     [
    #         r"p:\11211476-ragss\database\literature_reports\Literature Hijma\Hijma papers\2025_Hijmaetal_Nature.pdf"
    #     ]
    # )
    # split_docs = split_pdfs + split_dino
    # doc_ids = documents.index_documents(split_docs)

    # Load embedding model
    embedding_model_name = (
        "intfloat/multilingual-e5-large"  # "Qwen/Qwen3-Embedding-0.6B"
    )
    model_kwargs = {"device": "cpu", "trust_remote_code": False}
    embeddings = HuggingFaceEmbeddings(
        model_name=embedding_model_name, model_kwargs=model_kwargs, show_progress=True
    )

    if Path("faiss_index_").is_dir() and not reset_vectorstore:
        # Load the existing FAISS index
        vector_store = FAISS.load_local(
            r"p:\11211476-ragss\vectorstores\faiss_index_hijma_literature",
            embeddings,
            allow_dangerous_deserialization=True,
        )
    else:
        # Create FAISS vector store
        vector_store = FAISSVectorStore(embeddings)
        # vector_store_coroutine = vector_store.aadd_documents(
        #     documents=split_docs, ids=doc_ids
        # )
        # result = asyncio.run(vector_store_coroutine)

        # # Save the vector store
        # vector_store.save_local("faiss_index_")

    # Create a retriever. Search kwargs are based on trial and error, these seem to work
    # well for the current dataset.
    retriever = vector_store.as_retriever(
        search_type="similarity_score_threshold",
        search_kwargs={"score_threshold": 0.7, "k": 16},
    )

    # Load LLM model. Make sure Ollama is running and the model is available locally.
    llm = OllamaLLM(model="qwen3:latest", temperature=0.2, max_tokens=512)

    # Create a RetrievalQA chain using qwen3 model. Added /no_think to the system prompt
    # to avoid (time-consuming) thinking steps. Remove this line for a more thorough
    # answer and reasoned thinking steps.
    system_prompt = (
        "You are an expert earth scientist and a helpful assistant. "
        "You will be given a context and a question or statement. "
        "You will thorougly answer the question or react to the statement based on the context. "
        "If the context does not contain enough information to answer the question, "
        "you will say that you do not know or are not certain of the answer. "
        "You will not make up answers or provide information that is not in the context. "
        "You will not provide any additional information that is not in the context. "
        "You will provide the source of the information, such as the document name, URL or page number, "
        "Context: {context} "
        "/no_think"
    )
    # system_prompt = (
    #     "Je bent Gilles Erkens, expert op het gebied van bodemdaling, bodems, geologie en emissie van broeikasgassen "
    #     "Je krijgt een context en een vraag of stelling. "
    #     "Je zal een uitgebreid antwoord geven op de vraag of reageren op de stelling, "
    #     "Als er in de context niet genoeg informatie staat om de vraag te beantwoorden dan laat je dat weten. "
    #     "Je bedenkt geen antwoorden of geeft geen informatie die niet in de context staat. "
    #     "Je geeft geen extra informatie die niet in de context staat. "
    #     "Je geeft de bron van de informatie, zoals de documentnaam, URL of paginanummer, "
    #     "Context: {context} "
    #     "/no_think"
    # )
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            ("human", "{input}"),
        ]
    )
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    chain = create_retrieval_chain(retriever, question_answer_chain)

    reply = chain.invoke(
        {
            "input": "Describe the Holocene geology in the area of Delft-Schiedam",
        }
    )
    print("\n\n\nQ: " + reply["input"] + ":\n\nA: " + reply["answer"])
