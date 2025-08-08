from pathlib import Path

from ms5_ragss.chat import ChatBot
from ms5_ragss.chat_personalities import ChatPersonality

if __name__ == "__main__":
    chatbot = ChatBot(
        vector_store_path=[
            r"p:\11211476-ragss\vectorstores\faiss_index_boreholes_smalltest",
            r"p:\11211476-ragss\vectorstores\faiss_index_dinoloket",
        ],
        personality=ChatPersonality.SUBSURFACE_SCHEMATIZER,
        llm_model_name="qwen3:latest",
        retriever_k=100,
        retriever_score_threshold=0.7,
    )

    print(
        chatbot.answer_query(
            "In which boreholes can I find sand layers near location x = 80300, y = 449700?"
        )
    )
    print("Done.")
