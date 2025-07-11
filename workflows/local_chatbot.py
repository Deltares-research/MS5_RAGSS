from pathlib import Path

from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM

from ms5_ragss.chat_personalities import ChatPersonality


def create_chatbot_chain(
    vector_store_path: (
        Path | str
    ) = r"p:\11211476-ragss\vectorstores\faiss_index_hijma_literature",
    embedding_model_name: str = "intfloat/multilingual-e5-large",
    personality: ChatPersonality = ChatPersonality.EXPERT_EARTH_SCIENTIST,
):
    """
    Create a chatbot retrieval chain using a FAISS vector store, HuggingFace embeddings,
    and an Ollama LLM.

    Parameters
    ----------
    vector_store_path : Path or str, optional
        Path to the FAISS vector store directory.
    embedding_model_name : str, optional
        Name of the HuggingFace embedding model to use.
    personality : ChatPersonality, optional
        The chat personality (system prompt) to guide the LLM's responses.

    Returns
    -------
    RetrievalChain
        The retrieval chain for the chatbot.
    """
    # Load embedding model
    model_kwargs = {"device": "cpu", "trust_remote_code": False}
    embeddings = HuggingFaceEmbeddings(
        model_name=embedding_model_name, model_kwargs=model_kwargs
    )

    # Load the vector store (FAISS index)
    vector_store = FAISS.load_local(
        vector_store_path,
        embeddings,
        allow_dangerous_deserialization=True,
    )

    # Create a retriever from the vector store
    retriever = vector_store.as_retriever(
        search_type="similarity_score_threshold",
        search_kwargs={"score_threshold": 0.7, "k": 16},
    )

    # Load LLM model. Make sure Ollama is running and the model is available locally.
    llm = OllamaLLM(model="qwen3:latest", temperature=0.2, max_tokens=512)

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", personality.value),
            ("human", "{input}"),
        ]
    )
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    return create_retrieval_chain(retriever, question_answer_chain)


if __name__ == "__main__":
    chain = create_chatbot_chain(
        vector_store_path=r"p:\11211476-ragss\vectorstores\faiss_index_hijma_literature",
        personality=ChatPersonality.EXPERT_EARTH_SCIENTIST,
    )

    reply = chain.invoke(
        {
            "input": "What causes earthquakes in Groningen? ",
        }
    )
    print("\n\n\nQ: " + reply["input"] + ":\n\nA: " + reply["answer"])
