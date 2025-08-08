from pathlib import Path

from ms5_ragss.chat import ChatBot
from ms5_ragss.chat_personalities import ChatPersonality

if __name__ == "__main__":
    chatbot = ChatBot(
        vector_store_path=[
            r"p:\11211476-ragss\vectorstores\faiss_index_geology_nl",
        ],
        personality=ChatPersonality.SUBSURFACE_SCHEMATIZER,
        retriever_k=10,
        retriever_score_threshold=0.75,
    )

    print(
        chatbot.answer_query_with_spatial_context(
            "Describe how the subsurface is built up around x=136000 and y=445500"
        )
    )
    print("Done.")
